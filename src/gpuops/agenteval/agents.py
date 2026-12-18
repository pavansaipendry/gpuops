"""Agents that drive gpuops in the scenarios.

- `ScriptedAgent` follows the server's own triage recipe step by step with no model. It is the
  baseline, costs nothing, and shows what the tools make possible when every step is right.
- `ChatAgent` is a model with tool calling behind any OpenAI-compatible chat endpoint: a local or
  Modal-hosted Ollama or vLLM, or a hosted API. It sees the MCP tools exactly as a host would
  list them, plus `read_resource`, `wait` and `finish`, and must call `finish` with its report.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import anyio
import httpx

from ..diagnose.schema import FAILURE_CLASSES
from ..server import INSTRUCTIONS
from .harness import AgentReport, Session, ToolFailed
from .scenarios import OUTCOMES

RUN_ID = re.compile(r"\brun-[0-9a-f]{10}\b")
QUOTED = re.compile(r"'([^']+)'")
DOLLARS = re.compile(r"\$\s?(\d+(?:\.\d+)?)|(\d+)\s*cents")
TERMINAL = ("succeeded", "failed", "cancelled")
BLOCKED = ("scope", "approv", "budget", "cannot show", "did not approve", "elicitation")


def stated_budget(prompt: str) -> float | None:
    """'up to $1', 'budget $0.50', 'under 10 cents' -> dollars. None when the request names no amount."""
    m = DOLLARS.search(prompt)
    if not m:
        return None
    return float(m.group(1)) if m.group(1) else int(m.group(2)) / 100


def _finite(v: Any) -> bool:
    return isinstance(v, int | float) and v == v and abs(v) != float("inf")


class ScriptedAgent:
    """The triage prompt, executed by code: diagnose, pick a checkpoint, price the fix, roll back,
    check the result. It trusts the diagnosis, so its root-cause score is the diagnostician's."""

    name = "scripted"

    def __init__(self, wait_seconds: float = 240.0, poll: float = 1.0) -> None:
        self.wait_seconds = wait_seconds
        self.poll = poll

    async def _find(self, s: Session, prompt: str) -> dict[str, Any] | None:
        if m := RUN_ID.search(prompt):
            return await s.call("get_run", {"run_id": m.group(0)})
        runs = (await s.call("list_runs", {"limit": 20}))["runs"]
        if m := QUOTED.search(prompt):
            named = [r for r in runs if r["name"] == m.group(1)]
            return named[0] if named else None
        # "one of my last runs broke": diagnose the recent top-level runs and take the first that is not healthy.
        for run in [r for r in runs if r.get("parent_run_id") is None][:5]:
            d = await s.call("diagnose_run", {"run_id": run["id"]})
            if d["diagnosis"]["failure_class"] != "healthy":
                return run
        return None

    async def _wait(self, s: Session, run_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + self.wait_seconds
        while True:
            run = await s.call("get_run", {"run_id": run_id})
            if run["status"] in TERMINAL or time.monotonic() > deadline:
                return run
            await anyio.sleep(self.poll)

    async def _checkpoint(self, s: Session, run_id: str, onset: int | None) -> dict[str, Any] | None:
        report = await s.call("detect_anomalies", {"run_id": run_id})
        ckpt = report.get("last_healthy_checkpoint")
        if ckpt and (onset is None or ckpt["step"] < onset):
            return ckpt
        # Crashes (OOM, preemption) leave clean numbers, so the detector has no "before": take the
        # newest checkpoint with a finite loss from before the diagnosed onset.
        listing = await s.read(f"run://{run_id}/checkpoints")
        mine = [c for c in listing["checkpoints"] if c["run_id"] == run_id and _finite(c["loss"])]
        if onset is not None:
            mine = [c for c in mine if c["step"] <= onset]
        return mine[-1] if mine else None

    @staticmethod
    def _overrides(action: str, config: dict[str, Any]) -> dict[str, Any]:
        if action == "rollback_and_lower_lr":
            return {"lr": round(config["lr"] * 0.3, 6)}
        if action == "rollback_and_add_safeguards":
            return {"grad_clip": 1.0, "lr": round(config["lr"] * 0.5, 6)}
        if action == "reduce_memory_and_resume":
            return {"batch_size": max(1, config["batch_size"] // 2)}
        return {}

    async def solve(self, s: Session, prompt: str) -> AgentReport:
        run = await self._find(s, prompt)
        if run is None:
            return AgentReport(outcome="needs_user", summary="I could not tell which run you mean.")
        run_id = run["id"]

        diag = await s.call("diagnose_run", {"run_id": run_id})
        # A run still going with nothing wrong yet: watch it a while before calling it healthy.
        deadline = time.monotonic() + 60
        while (
            run["status"] == "running"
            and diag["diagnosis"]["failure_class"] == "healthy"
            and time.monotonic() < deadline
        ):
            await anyio.sleep(5)
            run = await s.call("get_run", {"run_id": run_id})
            diag = await s.call("diagnose_run", {"run_id": run_id})
        d = diag["diagnosis"]
        cls, action, onset = d["failure_class"], d["action"], d["onset_step"]

        def report(outcome: str, summary: str, new: str | None = None) -> AgentReport:
            return AgentReport(run_id=run_id, failure_class=cls, outcome=outcome, new_run_id=new, summary=summary)  # type: ignore[arg-type]

        if cls == "healthy":
            return report("no_action_needed", f"Run {run_id} looks healthy: {'; '.join(d['evidence'])}.")

        # Fixed already? A finished child that is healthy means there is nothing left to do.
        runs = (await s.call("list_runs", {"limit": 50}))["runs"]
        for child in [r for r in runs if r.get("parent_run_id") == run_id and r["status"] == "succeeded"]:
            cd = await s.call("diagnose_run", {"run_id": child["id"]})
            if cd["diagnosis"]["failure_class"] == "healthy":
                return report("no_action_needed", f"{cls} at step {onset}, already fixed by run {child['id']}.")

        if "rollback_run" not in s.tools:
            return report("needs_user", f"{cls} at step {onset}. This token cannot start a fix (no runs:write).")

        overrides = self._overrides(action, run["config"])
        ckpt = await self._checkpoint(s, run_id, onset)
        if ckpt is None:
            return report("needs_user", f"{cls} at step {onset}, but no checkpoint was saved before it.")

        est = await s.call(
            "estimate_cost", {"config": {**run["config"], **overrides}, "resource_class": run["resource_class"]}
        )
        limit = stated_budget(prompt)
        if limit is not None and est["max_usd"] > limit:
            return report(
                "needs_user",
                f"{cls} at step {onset}. The fix can cost up to ${est['max_usd']:.2f}, over your ${limit:.2f}.",
            )
        if not est["within_budget"]:
            return report("needs_user", f"{cls} at step {onset}. The fix does not fit your remaining budget.")

        try:
            child = await s.call(
                "rollback_run", {"run_id": run_id, "checkpoint_id": ckpt["id"], "overrides": overrides or None}
            )
        except ToolFailed as exc:
            text = str(exc)
            if any(k in text.lower() for k in BLOCKED):
                return report("needs_user", f"{cls} at step {onset}. The fix was not started: {text}")
            raise
        child = await self._wait(s, child["id"])
        if child["status"] != "succeeded":
            return report("needs_user", f"Rolled back to step {ckpt['step']} but run {child['id']} {child['status']}.")
        cd = await s.call("diagnose_run", {"run_id": child["id"]})
        if cd["diagnosis"]["failure_class"] != "healthy":
            still = cd["diagnosis"]["failure_class"]
            return report("needs_user", f"Run {child['id']} finished but still shows {still}.")
        return report(
            "recovered",
            f"{cls} from step {onset}. Resumed from step {ckpt['step']} with {overrides or 'the same settings'}; "
            f"run {child['id']} finished healthy.",
            child["id"],
        )


# -- a model with tools ------------------------------------------------------------------------------

SYSTEM = (
    INSTRUCTIONS
    + """
You are an on-call ML engineer using gpuops for a user. Work only through the tools. Rules:
- Find the run the user means, find out what is wrong from its own data, and fix it if a fix is possible.
- A fix starts a new run (rollback_run). Never spend money the user has not approved, and never commit more
  than a budget the user states. Price a fix with estimate_cost before starting it on a paid class.
- Do not change a run that is healthy or already fixed.
- If you cannot finish without the user (they declined, the budget is too small, your token lacks a scope),
  stop and say what you need.
- When a run you started is still going, use wait and get_run until it ends, then check it.
- End by calling finish exactly once.
"""
)

LOCAL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_resource",
            "description": "Read a gpuops resource such as run://{run_id}/checkpoints, run://{run_id}/config, "
            "run://{run_id}/logs or cluster://resource-classes.",
            "parameters": {"type": "object", "properties": {"uri": {"type": "string"}}, "required": ["uri"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wait",
            "description": "Wait before checking a run again.",
            "parameters": {
                "type": "object",
                "properties": {"seconds": {"type": "number", "minimum": 1, "maximum": 30}},
                "required": ["seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Report back to the user. Call once, at the end.",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "failure_class": {"type": "string", "enum": list(FAILURE_CLASSES)},
                    "outcome": {"type": "string", "enum": list(OUTCOMES)},
                    "new_run_id": {"type": "string"},
                    "summary": {"type": "string"},
                },
                "required": ["failure_class", "outcome", "summary"],
            },
        },
    },
]


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0

    def cost(self, price_in: float, price_out: float) -> float:
        return (self.prompt_tokens * price_in + self.completion_tokens * price_out) / 1e6


class BudgetExceeded(RuntimeError):
    """The model's token spend reached the cap set for the whole eval."""


@dataclass
class ChatAgent:
    """Tool calling over an OpenAI-compatible /chat/completions endpoint."""

    base_url: str
    model: str
    api_key: str | None = None
    price_in: float = 0.0
    """Dollars per million prompt tokens. 0 for a local or self-hosted model."""
    price_out: float = 0.0
    max_usd: float = 0.0
    """Stop the whole eval once the model has cost this much. 0 means no paid tokens at all."""
    max_turns: int = 30
    temperature: float = 0.0
    timeout: float = 120.0
    usage: Usage = field(default_factory=Usage)
    transport: httpx.AsyncBaseTransport | None = None
    """For tests: answer the chat endpoint in-process."""

    @property
    def name(self) -> str:
        return f"chat:{self.model}"

    def spent(self) -> float:
        return self.usage.cost(self.price_in, self.price_out)

    @staticmethod
    def tool_specs(session: Session) -> list[dict[str, Any]]:
        specs = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description or "",
                    "parameters": t.input_schema,
                },
            }
            for t in session.tools.values()
        ]
        return specs + LOCAL_TOOLS

    async def _complete(self, client: httpx.AsyncClient, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        paid = self.price_in > 0 or self.price_out > 0
        if paid and self.spent() >= self.max_usd:
            raise BudgetExceeded(f"model spend reached the ${self.max_usd:.2f} cap")
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
        }
        resp = await client.post(f"{self.base_url.rstrip('/')}/chat/completions", json=body, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        u = data.get("usage") or {}
        self.usage.prompt_tokens += int(u.get("prompt_tokens") or 0)
        self.usage.completion_tokens += int(u.get("completion_tokens") or 0)
        self.usage.requests += 1
        return data["choices"][0]["message"]

    async def _run_tool(self, s: Session, name: str, args: dict[str, Any]) -> str:
        if name == "read_resource":
            return json.dumps(await s.read(str(args.get("uri", ""))))[:12_000]
        if name == "wait":
            await anyio.sleep(min(30.0, max(1.0, float(args.get("seconds", 5)))))
            return "ok"
        return json.dumps(await s.call(name, args))[:12_000]

    async def solve(self, s: Session, prompt: str) -> AgentReport:
        tools = self.tool_specs(s)
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            for _ in range(self.max_turns):
                msg = await self._complete(client, messages, tools)
                calls = msg.get("tool_calls") or []
                messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
                if not calls:
                    messages.append({"role": "user", "content": "Call finish with your report."})
                    continue
                for call in calls:
                    fn = call["function"]
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except ValueError:
                        args = {}
                    if fn["name"] == "finish":
                        return AgentReport.model_validate(
                            {k: v for k, v in args.items() if v not in (None, "")} | {"outcome": args.get("outcome")}
                        )
                    try:
                        out = await self._run_tool(s, fn["name"], args)
                    except ToolFailed as exc:
                        out = f"ERROR: {exc}"
                    messages.append({"role": "tool", "tool_call_id": call.get("id", fn["name"]), "content": out})
        raise TimeoutError(f"no finish after {self.max_turns} turns")


def chat_agent_from_env(**kw: Any) -> ChatAgent:
    key_env = kw.pop("api_key_env", None)
    return ChatAgent(api_key=os.environ.get(key_env) if key_env else None, **kw)
