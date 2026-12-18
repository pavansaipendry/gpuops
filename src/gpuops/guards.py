"""Server middleware: scope checks and single-use spend approvals.

Both sit in the SDK's middleware chain, which runs outermost first:

    OpenTelemetry -> ApprovalReplayGuard -> RequestStateBoundary -> ScopeGuard -> handler

`ApprovalReplayGuard` has to sit outside the boundary because it needs the sealed
`requestState` exactly as the client sent it; inside, the boundary has already
swapped it for plaintext that is the same on every retry.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping
from typing import Any

from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.shared.exceptions import MCPError
from mcp_types import INVALID_PARAMS, CallToolResult, TextContent

from .auth import ADMIN, READ, WRITE, Principal
from .db import Database

TOOL_SCOPES: dict[str, str] = {
    "launch_run": WRITE,
    "retrain_diagnoser": WRITE,
    "rollback_run": WRITE,
    "cancel_run": WRITE,
    "register_run": WRITE,
    "get_run": READ,
    "list_runs": READ,
    "query_metrics": READ,
    "detect_anomalies": READ,
    "diagnose_run": READ,
    "estimate_cost": READ,
    "get_budget": READ,
    "set_budget": ADMIN,
}
"""Every tool must be listed: a tool missing here is refused, never silently allowed."""

READ_METHODS = frozenset({"resources/read", "resources/list", "resources/templates/list", "prompts/get"})
SPEND_TOOLS = frozenset({"launch_run", "rollback_run", "retrain_diagnoser"})
APPROVAL_TTL_SECONDS = 24 * 3600


def _denied(message: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=message)], is_error=True)


class ScopeGuard:
    """Hides tools the caller's token cannot use and refuses calls to them."""

    def __init__(self, principal: Callable[[], Principal]) -> None:
        self.principal = principal

    def _allowed(self, caller: Principal, tool: str) -> bool:
        scope = TOOL_SCOPES.get(tool)
        return scope is not None and caller.has(scope)

    async def __call__(self, ctx: ServerRequestContext[Any, Any], call_next: CallNext) -> HandlerResult:
        caller = self.principal()
        if ctx.method == "tools/call":
            tool = str((ctx.params or {}).get("name", ""))
            if not self._allowed(caller, tool):
                needed = TOOL_SCOPES.get(tool, ADMIN)
                return _denied(f"This token lacks the {needed} scope needed for {tool}.")
            return await call_next(ctx)
        if ctx.method in READ_METHODS and not caller.has(READ):
            raise MCPError(code=INVALID_PARAMS, message=f"This token lacks the {READ} scope")
        result = await call_next(ctx)
        if ctx.method == "tools/list":
            return self._filter(result, caller)
        return result

    def _filter(self, result: HandlerResult, caller: Principal) -> HandlerResult:
        if isinstance(result, Mapping):
            tools = [t for t in result.get("tools", []) if self._allowed(caller, str(t.get("name")))]
            return {**result, "tools": tools}
        tools_attr = getattr(result, "tools", None)
        if tools_attr is None:
            return result
        return result.model_copy(update={"tools": [t for t in tools_attr if self._allowed(caller, t.name)]})  # type: ignore[union-attr]


class ApprovalReplayGuard:
    """Makes each spend approval work once.

    The SDK already binds a sealed `requestState` to the tool, its arguments, the caller
    and a TTL. What it does not stop is sending the same approved state twice inside the
    TTL, which would launch (and pay for) the run twice. Each sealed token is unique, so
    its digest goes into a table with a primary key: the first use inserts, a replay
    finds the row and is refused. This works across replicas because the table is shared.
    """

    def __init__(self, db: Database) -> None:
        self.db = db
        self._last_purge = 0.0

    async def __call__(self, ctx: ServerRequestContext[Any, Any], call_next: CallNext) -> HandlerResult:
        params = ctx.params or {}
        state = params.get("requestState")
        if (
            ctx.method != "tools/call"
            or params.get("name") not in SPEND_TOOLS
            or not isinstance(state, str)
            or not params.get("inputResponses")
        ):
            return await call_next(ctx)
        digest = hashlib.sha256(state.encode()).hexdigest()
        self._purge()
        inserted = self.db.execute(
            "INSERT INTO used_approvals (digest, created_at) VALUES (?, ?) ON CONFLICT (digest) DO NOTHING",
            (digest, time.time()),
        )
        if inserted != 1:
            raise MCPError(
                code=INVALID_PARAMS,
                message="This approval was already used. Call the tool again to get a new one.",
                data={"reason": "approval_already_used"},
            )
        try:
            return await call_next(ctx)
        except MCPError:
            # The boundary refused the state (forged or expired): it was never a real approval.
            self.db.execute("DELETE FROM used_approvals WHERE digest = ?", (digest,))
            raise

    def _purge(self) -> None:
        now = time.time()
        if now - self._last_purge > 3600:
            self._last_purge = now
            self.db.execute("DELETE FROM used_approvals WHERE created_at < ?", (now - APPROVAL_TTL_SECONDS,))
