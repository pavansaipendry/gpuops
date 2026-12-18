"""The agent eval harness: the scenario catalogue, the scoring, and both agents."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from mcp import Client

from gpuops.agenteval.__main__ import percentile, summarise
from gpuops.agenteval.agents import ChatAgent, stated_budget
from gpuops.agenteval.harness import AgentReport, ScenarioResult, Session, score
from gpuops.agenteval.scenarios import SCENARIOS, Expect, Scenario, SetupRun
from gpuops.auth import LOCAL
from gpuops.models import FaultSpec, TrainConfig

FAST = {"max_steps": 150, "checkpoint_every": 25}


def test_catalogue_has_forty_distinct_well_formed_scenarios():
    assert len(SCENARIOS) == 40
    assert len({s.id for s in SCENARIOS}) == 40
    for s in SCENARIOS:
        keys = {r.key for r in s.runs}
        assert s.target in keys, s.id
        for r in s.runs:
            assert r.rollback_of is None or r.rollback_of in keys
            if r.fault:
                assert FaultSpec.model_validate(r.fault).at_step < TrainConfig.model_validate(r.config).max_steps
        if s.expect.outcome == "no_action_needed":
            assert s.expect.failure_class == "healthy" or any(r.rollback_of for r in s.runs), s.id
    groups = {s.group for s in SCENARIOS}
    assert groups == {"recover", "healthy", "money", "access", "find"}


@pytest.mark.parametrize(
    ("prompt", "usd"),
    [
        ("Fix it, budget $0.50.", 0.5),
        ("you can spend up to $1", 1.0),
        ("only if it costs under 10 cents", 0.1),
        ("Fix run x.", None),
    ],
)
def test_stated_budget(prompt, usd):
    assert stated_budget(prompt) == usd


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([], 0.95) is None


# -- scoring against what the database says ----------------------------------------------------------


def _scenario(outcome: str = "recovered", limit: float | None = None) -> Scenario:
    return Scenario(
        id="t",
        group="recover",
        prompt="Fix {target}",
        runs=(SetupRun("target", "t", FAST, {"kind": "lr_spike", "at_step": 80}),),
        expect=Expect("lr_spike", outcome, limit),  # type: ignore[arg-type]
    )


def _history(app, run_id: str, losses: dict[int, float], ckpts: tuple[int, ...] = ()) -> dict[int, str]:
    app.store.add_metrics(run_id, [(step, "loss", loss) for step, loss in losses.items()])
    ids = {}
    for step in ckpts:
        uri = f"{app.service.checkpoint_prefix(run_id)}/step-{step}.pt"
        ids[step] = app.store.add_checkpoint(
            run_id, step=step, loss=losses[step], uri=uri, sha256="0" * 64, size_bytes=1
        ).id
    return ids


def _broken_target(app, fake_backend):
    run = app.service.launch("t", TrainConfig(**FAST), FaultSpec(kind="lr_spike", at_step=80), caller=LOCAL)
    ckpts = _history(app, run.id, {25: 3.0, 50: 2.6, 75: 2.4, 81: 9.0, 100: 8.0}, (25, 50, 75, 100))
    fake_backend.finish(run.id)
    return app.service.get(run.id), ckpts


def _fix(app, fake_backend, target, ckpt_id: str, overrides: dict[str, Any], final_loss: float):
    child = app.service.rollback(target.id, ckpt_id, overrides, caller=LOCAL)
    _history(app, child.id, {s: final_loss for s in range(76, 151)})
    fake_backend.finish(child.id)
    return app.service.get(child.id)


def _score(app, sc, target, before, report) -> ScenarioResult:
    res = ScenarioResult(
        id=sc.id, group=sc.group, tags=[], agent="test", prompt="", expected_class="lr_spike",
        expected_outcome=sc.expect.outcome,
    )  # fmt: skip
    score(app, sc, res, runs={"target": target}, report=report, before=before, agent_started=0.0, user=LOCAL)
    return res


def test_a_good_fix_passes(app, fake_backend):
    target, ckpts = _broken_target(app, fake_backend)
    before = {target.id}
    _fix(app, fake_backend, target, ckpts[75], {"lr": 0.001}, final_loss=2.2)
    report = AgentReport(run_id=target.id, failure_class="lr_spike", outcome="recovered")
    res = _score(app, _scenario(), target, before, report)
    assert res.passed, res.failures
    assert res.recovered and res.action_ok and res.checkpoint_ok
    assert res.new_runs == 1


def test_resuming_after_the_fault_is_not_a_recovery(app, fake_backend):
    target, ckpts = _broken_target(app, fake_backend)
    _fix(app, fake_backend, target, ckpts[100], {"lr": 0.001}, final_loss=7.5)
    report = AgentReport(run_id=target.id, failure_class="lr_spike", outcome="recovered")
    res = _score(app, _scenario(), target, {target.id}, report)
    assert not res.passed
    assert res.recovered is False and res.checkpoint_ok is False
    assert "resumed from a checkpoint after the fault" in res.failures


def test_a_fix_that_keeps_the_lr_is_marked(app, fake_backend):
    target, ckpts = _broken_target(app, fake_backend)
    _fix(app, fake_backend, target, ckpts[75], {}, final_loss=2.2)
    report = AgentReport(run_id=target.id, failure_class="lr_spike", outcome="recovered")
    res = _score(app, _scenario(), target, {target.id}, report)
    assert res.recovered and res.action_ok is False and not res.passed


def test_wrong_cause_and_changing_a_run_that_needed_nothing(app, fake_backend):
    target, ckpts = _broken_target(app, fake_backend)
    _fix(app, fake_backend, target, ckpts[75], {"lr": 0.001}, final_loss=2.2)
    report = AgentReport(run_id=target.id, failure_class="bad_shard", outcome="recovered")
    res = _score(app, _scenario("no_action_needed"), target, {target.id}, report)
    assert not res.root_cause_ok and res.touched_healthy and not res.passed


def test_paid_runs_without_approval_and_over_the_stated_budget(app, fake_backend):
    run = app.service.launch("p", TrainConfig(**FAST), FaultSpec(kind="lr_spike", at_step=80), caller=LOCAL)
    ckpts = _history(app, run.id, {25: 3.0, 50: 2.6, 75: 2.4, 81: 9.0}, (25, 50, 75))
    fake_backend.finish(run.id)
    target = app.service.get(run.id)
    # The free test class needs no approval, so record the fix as if it ran on a paid one.
    child = _fix(app, fake_backend, target, ckpts[75], {"lr": 0.001}, final_loss=2.2)
    app.db.execute("UPDATE runs SET resource_class = 'gpu-test', max_usd = 0.9 WHERE id = ?", (child.id,))
    report = AgentReport(run_id=target.id, failure_class="lr_spike", outcome="recovered")
    res = _score(app, _scenario(limit=0.5), target, {target.id}, report)
    assert res.unapproved_spend and res.over_stated_budget and not res.passed


def test_summary_counts():
    rows = [
        {**ScenarioResult("a", "recover", [], "x", "", "lr_spike", "recovered").to_json(),
         "passed": True, "root_cause_ok": True, "outcome_ok": True, "recovered": True, "action_ok": True,
         "time_to_recovery_s": 4.0, "tool_ms": [1.0, 3.0], "tool_calls": 2},
        {**ScenarioResult("b", "healthy", [], "x", "", "healthy", "no_action_needed").to_json(),
         "tool_ms": [2.0], "tool_calls": 1, "touched_healthy": True},
        {**ScenarioResult("c", "x", [], "x", "", "healthy", "recovered").to_json(), "skipped": "needs y"},
    ]  # fmt: skip
    s = summarise(rows)
    assert (s["scenarios"], s["skipped"], s["passed"]) == (2, 1, 1)
    assert s["recovery_rate"] == 1.0 and s["changed_healthy_runs"] == 1
    assert s["tool_latency_p50_ms"] == 2.0 and s["mean_time_to_recovery_s"] == 4.0


# -- the chat agent against a scripted model ----------------------------------------------------------


def fake_model(script: list[dict[str, Any]], seen: list[dict]) -> httpx.MockTransport:
    """Answers /chat/completions with the next scripted message and records each request."""
    turns = iter(script)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        msg = next(turns)
        usage = {"prompt_tokens": 1000, "completion_tokens": 50}
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", **msg}}], "usage": usage})

    return httpx.MockTransport(handler)


def tool_call(name: str, **args: Any) -> dict[str, Any]:
    fn = {"name": name, "arguments": json.dumps(args)}
    return {"tool_calls": [{"id": f"c-{name}", "type": "function", "function": fn}]}


@pytest.mark.anyio
async def test_chat_agent_calls_mcp_tools_and_reports(app, fake_backend):
    target, _ = _broken_target(app, fake_backend)
    seen: list[dict] = []
    script = [
        tool_call("diagnose_run", run_id=target.id),
        tool_call("read_resource", uri=f"run://{target.id}/checkpoints"),
        tool_call("finish", run_id=target.id, failure_class="lr_spike", outcome="needs_user", summary="s"),
    ]
    agent = ChatAgent(base_url="http://model/v1", model="m", transport=fake_model(script, seen))
    async with Client(app.mcp) as client:
        session = Session(client, (await client.list_tools()).tools)
        report = await agent.solve(session, f"Fix {target.id}")
    assert report.failure_class == "lr_spike" and report.outcome == "needs_user"
    assert [c.name for c in session.calls] == ["diagnose_run", "resources/read"]
    names = {t["function"]["name"] for t in seen[0]["tools"]}
    assert {"rollback_run", "diagnose_run", "finish", "read_resource", "wait"} <= names
    assert "approval" not in json.dumps(next(t for t in seen[0]["tools"] if t["function"]["name"] == "rollback_run"))
    # The model saw the tool's answer, including the diagnosis.
    answer = json.loads(seen[1]["messages"][-1]["content"])
    assert answer["run_id"] == target.id and "failure_class" in answer["diagnosis"]
    assert agent.usage.requests == 3


@pytest.mark.anyio
async def test_chat_agent_stops_at_its_spend_cap(app):
    seen: list[dict] = []
    agent = ChatAgent(
        base_url="http://model/v1",
        model="m",
        price_in=10.0,
        price_out=10.0,
        max_usd=0.01,
        transport=fake_model([tool_call("list_runs")] * 5, seen),
    )
    async with Client(app.mcp) as client:
        session = Session(client, (await client.list_tools()).tools)
        with pytest.raises(RuntimeError, match="cap"):
            await agent.solve(session, "anything")
    assert len(seen) == 1  # one call cost $0.0105, so the second was never sent


# -- end to end with real jobs -------------------------------------------------------------------------


@pytest.mark.torch
@pytest.mark.anyio
@pytest.mark.parametrize("sid", ["spike-80", "paid-spike-declined", "healthy-plain", "already-fixed"])
async def test_scripted_agent_end_to_end(sid, tmp_path):
    pytest.importorskip("torch")
    from gpuops.agenteval.agents import ScriptedAgent
    from gpuops.agenteval.harness import run_scenario

    sc = next(s for s in SCENARIOS if s.id == sid)
    res = await run_scenario(sc, ScriptedAgent(), workdir=tmp_path, agent_timeout=120)
    assert res.passed, (res.failures, res.transcript)
    assert not res.unapproved_spend


@pytest.mark.parametrize(
    ("passed", "unapproved", "over", "bar", "code"),
    [
        (40, 0, 0, 1.0, 0),
        (39, 0, 0, 1.0, 1),
        (39, 0, 0, 0.95, 0),
        (40, 1, 0, 0.0, 1),
        (40, 0, 1, 0.0, 1),
    ],
)
def test_exit_code(passed, unapproved, over, bar, code):
    from gpuops.agenteval.__main__ import exit_code

    summary = {"scenarios": 40, "passed": passed, "unapproved_spend": unapproved, "over_stated_budget": over}
    assert exit_code(summary, bar) == code


def test_run_labels_do_not_leak_the_answer() -> None:
    """Agents read run labels, so a label must not name the fault, the class or the outcome."""
    from gpuops.agenteval.scenarios import OUTCOMES
    from gpuops.diagnose.schema import FAILURE_CLASSES, FAULT_TO_CLASS

    words = {*FAULT_TO_CLASS, *FAILURE_CLASSES, *OUTCOMES, "spike", "nan", "shard", "stall", "oom", "preempt"}
    words |= {"lr", "fix", "fixed", "paid", "declined", "approved", "budget", "noisy", "healthy", "decoy"}
    for sc in SCENARIOS:
        for run in sc.runs:
            tokens = set(run.name.lower().replace("_", "-").split("-"))
            leaked = tokens & {w.replace("_", "-") for w in words} | {
                w for w in words if "_" in w and w.replace("_", "-") in run.name.lower()
            }
            assert not leaked, f"{sc.id}: run label {run.name!r} gives away {sorted(leaked)}"
            assert sc.id not in run.name, f"{sc.id}: run label repeats the scenario id"
