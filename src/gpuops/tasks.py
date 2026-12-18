"""The `io.modelcontextprotocol/tasks` extension (SEP-2663) for long-running tools.

A training run outlives any single request. When a client declares the extension
on a `tools/call`, `launch_run` and `rollback_run` answer with a task instead of
the run, and the client polls `tasks/get` until the run finishes. Clients that do
not declare it get the run back as a plain result and poll `get_run`, so nobody
is left out.

Tasks are rows in the database, bound to the caller that created them, so any
replica can answer for any task and nobody can read someone else's. Task ids are
random and long enough to treat as bearer secrets, and there is deliberately no
`tasks/list`.
"""

from __future__ import annotations

import json
import secrets
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

import anyio
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.extension import Extension, MethodBinding
from mcp.shared.exceptions import MCPError
from mcp_types import (
    INVALID_PARAMS,
    MISSING_REQUIRED_CLIENT_CAPABILITY,
    CallToolRequestParams,
    CallToolResult,
    RequestParams,
)
from pydantic import Field

from .auth import READ, WRITE, Principal
from .db import Database
from .models import Run, RunStatus, TaskInfo, to_dict
from .service import RunService
from .store import NotFound

IDENTIFIER = "io.modelcontextprotocol/tasks"
TASK_TOOLS = frozenset({"launch_run", "rollback_run", "retrain_diagnoser"})
TTL_MS = 7 * 24 * 3600 * 1000
POLL_MS = 5000


class TaskIdParams(RequestParams):
    task_id: str = Field(alias="taskId")


class UpdateTaskParams(TaskIdParams):
    input_responses: dict[str, Any] | None = Field(default=None, alias="inputResponses")


class TaskStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    def create(self, subject: str, tool: str, run_id: str, ttl_ms: int | None = TTL_MS) -> TaskInfo:
        task_id = "task_" + secrets.token_urlsafe(24)
        now = time.time()
        self.db.execute(
            "INSERT INTO tasks (id, subject, tool, run_id, created_at, ttl_ms) VALUES (?, ?, ?, ?, ?, ?)",
            (task_id, subject, tool, run_id, now, ttl_ms),
        )
        return TaskInfo(id=task_id, subject=subject, tool=tool, run_id=run_id, created_at=now, ttl_ms=ttl_ms)

    def get(self, task_id: str, caller: Principal) -> TaskInfo:
        row = self.db.fetchone("SELECT * FROM tasks WHERE id = ?", (task_id,))
        if row is None:
            raise NotFound(task_id)
        task = TaskInfo.model_validate(row)
        expired = task.ttl_ms is not None and time.time() > task.created_at + task.ttl_ms / 1000
        if expired or (task.subject != caller.subject and not caller.admin):
            raise NotFound(task_id)
        return task


def _iso(ts: float | None) -> str:
    return datetime.fromtimestamp(ts or time.time(), UTC).isoformat().replace("+00:00", "Z")


def _declared(ctx: ServerRequestContext[Any, Any]) -> bool:
    caps = getattr(ctx.session, "client_capabilities", None)
    extensions = getattr(caps, "extensions", None) or {}
    return IDENTIFIER in extensions


def _missing_capability() -> MCPError:
    return MCPError(
        code=MISSING_REQUIRED_CLIENT_CAPABILITY,
        message="This method needs the io.modelcontextprotocol/tasks extension",
        data={"requiredCapabilities": {"extensions": {IDENTIFIER: {}}}},
    )


def _not_found(task_id: str) -> MCPError:
    return MCPError(code=INVALID_PARAMS, message=f"Unknown or expired task {task_id!r}")


def run_result(run: Run) -> dict[str, Any]:
    """The CallToolResult the original call would have returned, as it stands now."""
    data = to_dict(run)
    failed = run.status == RunStatus.FAILED
    result = CallToolResult(
        content=[{"type": "text", "text": json.dumps(data, indent=2)}],  # type: ignore[list-item]
        structured_content=data,
        is_error=failed,
    )
    return result.model_dump(by_alias=True, mode="json", exclude_none=True, exclude={"result_type"})


def task_payload(task: TaskInfo, run: Run, *, result_type: str) -> dict[str, Any]:
    """The wire task object. A finished run is `completed` with the run as its result; a run that
    failed is still `completed`, with `isError: true`, because the tool call itself worked."""
    if run.status == RunStatus.CANCELLED:
        status = "cancelled"
    elif run.status.terminal:
        status = "completed"
    else:
        status = "working"
    step = f"step {run.last_step} of {run.config.max_steps}" if run.last_step is not None else "starting"
    payload: dict[str, Any] = {
        "resultType": result_type,
        "taskId": task.id,
        "status": status,
        "statusMessage": run.message or f"run {run.id} {run.status.value}, {step}",
        "createdAt": _iso(task.created_at),
        "lastUpdatedAt": _iso(run.finished_at or run.last_metric_at or run.started_at or task.created_at),
        "ttlMs": task.ttl_ms,
        "pollIntervalMs": POLL_MS,
    }
    if status == "completed":
        payload["result"] = run_result(run)
    return payload


class TasksExtension(Extension):
    identifier = IDENTIFIER

    def __init__(
        self,
        service: RunService,
        tasks: TaskStore,
        principal: Callable[[], Principal],
        tools: frozenset[str] = TASK_TOOLS,
    ) -> None:
        self.service = service
        self.tasks = tasks
        self.principal = principal
        self.task_tools = tools

    async def intercept_tool_call(
        self, params: CallToolRequestParams, ctx: ServerRequestContext[Any, Any], call_next: CallNext
    ) -> HandlerResult:
        result = await call_next(ctx)
        if params.name not in self.task_tools or not _declared(ctx):
            return result
        if not isinstance(result, CallToolResult) or result.is_error or not result.structured_content:
            return result  # an error, or an approval question: answer as is
        run_id = result.structured_content.get("id")
        if not isinstance(run_id, str):
            return result
        caller = self.principal()

        def create() -> dict[str, Any]:
            task = self.tasks.create(caller.subject, params.name, run_id)
            return task_payload(task, self.service.store.get_run(run_id), result_type="task")

        return await anyio.to_thread.run_sync(create)

    def methods(self) -> Sequence[MethodBinding]:
        return [
            MethodBinding("tasks/get", TaskIdParams, self._get),
            MethodBinding("tasks/update", UpdateTaskParams, self._update),
            MethodBinding("tasks/cancel", TaskIdParams, self._cancel),
        ]

    def _load(self, ctx: ServerRequestContext[Any, Any], task_id: str, scope: str = READ) -> TaskInfo:
        if not _declared(ctx):
            raise _missing_capability()
        caller = self.principal()
        if not caller.has(scope):
            raise MCPError(code=INVALID_PARAMS, message=f"This token lacks the {scope} scope")
        try:
            return self.tasks.get(task_id, caller)
        except NotFound:
            raise _not_found(task_id) from None

    async def _get(self, ctx: ServerRequestContext[Any, Any], params: TaskIdParams) -> HandlerResult:
        task = self._load(ctx, params.task_id)
        run = await anyio.to_thread.run_sync(self.service.reconcile, task.run_id)
        return task_payload(task, run, result_type="complete")

    async def _update(self, ctx: ServerRequestContext[Any, Any], params: UpdateTaskParams) -> HandlerResult:
        # Runs never wait for input once started (approval happens before the task exists), so
        # there is nothing outstanding; the spec says to ignore responses for unknown keys.
        self._load(ctx, params.task_id, WRITE)
        return {"resultType": "complete"}

    async def _cancel(self, ctx: ServerRequestContext[Any, Any], params: TaskIdParams) -> HandlerResult:
        task = self._load(ctx, params.task_id, WRITE)
        caller = self.principal()

        def cancel() -> None:
            run = self.service.reconcile(task.run_id)
            if not run.status.terminal:
                self.service.cancel(task.run_id, caller)

        await anyio.to_thread.run_sync(cancel)
        return {"resultType": "complete"}
