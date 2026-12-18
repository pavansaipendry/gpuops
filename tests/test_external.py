"""Runs gpuops did not launch: registering them, what their token may do, and how every read tool
treats them."""

import json
import os
import subprocess
import sys

import httpx
import pytest
from mcp import Client
from starlette.applications import Starlette

from gpuops import ingest as ingest_module
from gpuops.diagnose.window import render
from gpuops.models import EXTERNAL_BACKEND, ExternalRunConfig, RunStatus, TrainConfig
from gpuops.service import ServiceError
from gpuops.tokens import ingest_token, verify_ingest_token

from .conftest import SECRET

pytestmark = pytest.mark.anyio


@pytest.fixture
def client(app):
    asgi = Starlette(routes=app.ingest.routes())
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="http://ingest")


def auth(run_id: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {ingest_token(SECRET, run_id)}"}


def points(*rows: tuple[int, dict[str, float]]) -> dict:
    return {"points": [{"step": s, "metrics": m} for s, m in rows]}


async def test_register_gives_the_job_what_it_needs(app, fake_backend):
    reg = app.service.register_external("llama-sft", ExternalRunConfig(lr=2e-4))
    run = reg.run
    assert run.backend == EXTERNAL_BACKEND
    assert run.status == RunStatus.QUEUED
    assert run.max_usd == 0 and run.max_seconds is None
    assert run.external == ExternalRunConfig(lr=2e-4)
    assert reg.env == {
        "GPUOPS_RUN_ID": run.id,
        "GPUOPS_INGEST_URL": app.settings.ingest_url,
        "GPUOPS_INGEST_TOKEN": reg.ingest_token,
    }
    assert verify_ingest_token(SECRET, run.id, reg.ingest_token)
    assert fake_backend.submitted == []  # gpuops starts nothing; the job runs wherever its owner runs it


async def test_register_hands_out_the_public_ingest_url(app):
    settings = app.settings.__class__(**{**app.settings.__dict__, "public_ingest_url": "https://gpuops.example.com/"})
    app.service.settings = settings
    assert app.service.register_external("x").ingest_url == "https://gpuops.example.com"


async def test_a_reported_run_goes_through_its_whole_life(app, client):
    run = app.service.register_external("ext").run
    h = auth(run.id)

    resp = await client.post(
        f"/v1/runs/{run.id}/status",
        json={"state": "running", "config": {"lr": 3e-4, "batch_size": 256, "framework": "transformers"}},
        headers=h,
    )
    assert resp.json() == {"status": "running"}
    got = app.service.get(run.id)
    assert got.status == RunStatus.RUNNING and got.started_at is not None
    assert got.external == ExternalRunConfig(lr=3e-4, batch_size=256, framework="transformers")

    resp = await client.post(f"/v1/runs/{run.id}/metrics", json=points((1, {"loss": 2.5})), headers=h)
    assert resp.json() == {"accepted": 1, "status": "running"}
    resp = await client.post(f"/v1/runs/{run.id}/logs", json={"lines": ["warming up", "", "  indented\n"]}, headers=h)
    assert resp.json() == {"accepted": 2, "status": "running"}
    # Checkpoints of an outside run point into its owner's storage, and need no hash.
    resp = await client.post(
        f"/v1/runs/{run.id}/checkpoints", json={"step": 1, "uri": "/scratch/me/checkpoint-1"}, headers=h
    )
    assert resp.status_code == 200, resp.text

    resp = await client.post(f"/v1/runs/{run.id}/status", json={"state": "succeeded", "exit_code": 0}, headers=h)
    assert resp.json() == {"status": "succeeded"}
    done = app.service.get(run.id)
    assert done.status == RunStatus.SUCCEEDED and done.exit_code == 0 and done.finished_at is not None
    assert done.last_step == 1
    assert app.service.logs(run.id).lines == ["warming up", "  indented"]
    assert app.service.logs(run.id).eof
    assert [c.uri for c in app.service.checkpoints(run.id).checkpoints] == ["/scratch/me/checkpoint-1"]


async def test_first_metric_alone_turns_the_run_running(app, client):
    run = app.service.register_external("ext").run
    resp = await client.post(f"/v1/runs/{run.id}/metrics", json=points((1, {"loss": 2.0})), headers=auth(run.id))
    assert resp.json()["status"] == "running"
    assert app.service.get(run.id).status == RunStatus.RUNNING


async def test_a_token_writes_only_to_its_own_run(app, client):
    mine = app.service.register_external("mine").run
    other = app.service.register_external("other").run
    for path, body in (
        ("status", {"state": "failed"}),
        ("logs", {"lines": ["x"]}),
        ("metrics", points((1, {"loss": 1.0}))),
    ):
        assert (await client.post(f"/v1/runs/{other.id}/{path}", json=body, headers=auth(mine.id))).status_code == 401
        assert (await client.post(f"/v1/runs/{other.id}/{path}", json=body)).status_code == 401
    assert app.service.get(other.id).status == RunStatus.QUEUED


async def test_a_launched_run_cannot_report_its_own_status_or_logs(app, client):
    run = app.service.launch("launched", TrainConfig())
    h = auth(run.id)
    assert (await client.post(f"/v1/runs/{run.id}/status", json={"state": "succeeded"}, headers=h)).status_code == 409
    assert (await client.post(f"/v1/runs/{run.id}/logs", json={"lines": ["x"]}, headers=h)).status_code == 409
    assert app.service.get(run.id).status == RunStatus.RUNNING


async def test_a_launched_runs_checkpoints_still_need_its_prefix_and_hash(app, client):
    run = app.service.launch("launched", TrainConfig())
    body = {"step": 1, "uri": "/scratch/me/checkpoint-1"}
    assert (await client.post(f"/v1/runs/{run.id}/checkpoints", json=body, headers=auth(run.id))).status_code == 422


async def test_status_reports_are_checked(app, client):
    run = app.service.register_external("ext").run
    h = auth(run.id)
    for body in (
        {"state": "cancelled"},  # only a person cancels
        {"state": "running", "config": {"lr": -1}},
        {"state": "running", "config": {"n_layer": 2}},
        {"state": "failed", "message": "x" * 501},
    ):
        resp = await client.post(f"/v1/runs/{run.id}/status", json=body, headers=h)
        assert resp.status_code == 422, body
    assert app.service.get(run.id).status == RunStatus.QUEUED


async def test_config_reports_merge(app, client):
    run = app.service.register_external("ext", ExternalRunConfig(lr=1e-3, max_steps=100)).run
    body = {"state": "running", "config": {"batch_size": 32, "max_steps": 500}}
    await client.post(f"/v1/runs/{run.id}/status", json=body, headers=auth(run.id))
    assert app.service.get(run.id).external == ExternalRunConfig(lr=1e-3, batch_size=32, max_steps=500)


async def test_cancel_reaches_the_job_at_its_next_report_and_sticks(app, client):
    run = app.service.register_external("ext").run
    h = auth(run.id)
    await client.post(f"/v1/runs/{run.id}/status", json={"state": "running"}, headers=h)
    cancelled = app.service.cancel(run.id)
    assert cancelled.status == RunStatus.CANCELLED
    assert "next report" in (cancelled.message or "")
    resp = await client.post(f"/v1/runs/{run.id}/metrics", json=points((5, {"loss": 1.0})), headers=h)
    assert resp.json()["status"] == "cancelled"
    resp = await client.post(f"/v1/runs/{run.id}/status", json={"state": "succeeded"}, headers=h)
    assert resp.json() == {"status": "cancelled"}


async def test_logs_keep_the_newest_lines_and_cursors_survive(app, client, monkeypatch):
    monkeypatch.setattr(ingest_module, "KEEP_LOG_LINES", 5)
    run = app.service.register_external("ext").run
    h = auth(run.id)
    await client.post(f"/v1/runs/{run.id}/logs", json={"lines": [f"a{i}" for i in range(4)]}, headers=h)
    first = app.service.logs(run.id, limit=2)
    assert first.lines == ["a0", "a1"] and not first.eof
    await client.post(f"/v1/runs/{run.id}/logs", json={"lines": [f"b{i}" for i in range(4)]}, headers=h)
    # a0..a2 have been dropped; reading on from the old cursor gives what is left, in order.
    assert app.service.logs(run.id, since=first.next_since).lines == ["a3", "b0", "b1", "b2", "b3"]
    long = "x" * (ingest_module.MAX_LOG_LINE_CHARS + 50)
    await client.post(f"/v1/runs/{run.id}/logs", json={"lines": [long]}, headers=h)
    assert len(app.service.logs(run.id, since=8).lines[0]) == ingest_module.MAX_LOG_LINE_CHARS
    too_many = {"lines": ["x"] * (ingest_module.MAX_LOG_LINES + 1)}
    assert (await client.post(f"/v1/runs/{run.id}/logs", json=too_many, headers=h)).status_code == 422


async def test_rollback_is_refused_with_a_way_forward(app, client):
    run = app.service.register_external("ext").run
    with pytest.raises(ServiceError, match="cannot restart it"):
        app.service.rollback(run.id, checkpoint_id=None)
    with pytest.raises(ServiceError, match="cannot restart it"):
        app.service.rollback_plan(run.id, None, None)


async def test_detection_and_diagnosis_read_the_reported_run(app, client):
    run = app.service.register_external("nan-hunt-on-my-cluster").run
    h = auth(run.id)
    await client.post(
        f"/v1/runs/{run.id}/status",
        json={"state": "running", "config": {"lr": 3e-4, "batch_size": 64, "framework": "lightning"}},
        headers=h,
    )
    rows = [(s, {"loss": 3.0 - s * 0.01, "grad_norm": 1.0, "lr": 3e-4, "step_time": 0.2}) for s in range(1, 61)]
    rows += [(s, {"loss": float("nan"), "grad_norm": float("inf"), "lr": 3e-4, "step_time": 0.2}) for s in (61, 62)]
    # json.dumps writes NaN and Infinity, as the reporter does.
    body = json.dumps(points(*rows))
    await client.post(f"/v1/runs/{run.id}/metrics", content=body, headers=h)

    report = app.service.detect(run.id)
    assert not report.healthy
    assert report.first_bad_step == 61

    inp = app.service.diagnosis_input(run.id)
    assert inp.config == {"lr": 3e-4, "batch_size": 64}  # the reported numbers, not a default TrainConfig
    text = render(inp)
    assert run.name not in text and "lightning" not in text
    assert text.startswith(f"Run {run.id}:")

    result = app.service.diagnose(run.id)
    assert result.diagnosis.failure_class == "nan_loss"
    assert result.diagnosis.onset_step == 61


async def test_a_crash_traceback_reaches_the_diagnosis(app, client):
    run = app.service.register_external("ext").run
    h = auth(run.id)
    rows = [(s, {"loss": 2.0, "grad_norm": 1.0, "step_time": 0.1}) for s in range(1, 30)]
    await client.post(f"/v1/runs/{run.id}/metrics", json=points(*rows), headers=h)
    trace = [
        "Traceback (most recent call last):",
        '  File "train.py", line 80, in <module>',
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
    ]
    await client.post(f"/v1/runs/{run.id}/logs", json={"lines": trace}, headers=h)
    await client.post(f"/v1/runs/{run.id}/status", json={"state": "failed", "exit_code": 1}, headers=h)
    result = app.service.diagnose(run.id)
    assert result.diagnosis.failure_class == "oom"


async def test_a_run_that_stops_reporting_is_flagged_as_stalled(app, client):
    run = app.service.register_external("ext").run
    rows = [(s, {"loss": 2.0}) for s in range(1, 20)]
    await client.post(f"/v1/runs/{run.id}/metrics", json=points(*rows), headers=auth(run.id))
    app.store.db.execute("UPDATE runs SET last_metric_at = last_metric_at - 600 WHERE id = ?", (run.id,))
    kinds = [a.kind for a in app.service.detect(run.id).anomalies]
    assert "stalled" in kinds


async def test_other_users_cannot_see_an_external_run(app):
    from gpuops.auth import READ, WRITE, Principal

    alice = Principal("alice", frozenset({READ, WRITE}))
    bob = Principal("bob", frozenset({READ, WRITE}))
    run = app.service.register_external("ext", caller=alice).run
    assert run.owner == "alice"
    with pytest.raises(LookupError):
        app.service.get(run.id, bob)
    assert app.service.list_runs(caller=bob) == []


async def test_register_run_tool(app):
    async with Client(app.mcp) as c:
        result = await c.call_tool("register_run", {"name": "from-the-agent", "config": {"lr": 0.001}})
        assert not result.is_error, result
        out = result.structured_content
        assert out["run"]["backend"] == "external"
        assert out["run"]["external"]["lr"] == 0.001
        assert out["env"]["GPUOPS_RUN_ID"] == out["run"]["id"]
        cfg = await c.read_resource(f"run://{out['run']['id']}/config")
        assert '"lr":0.001' in cfg.contents[0].text.replace(" ", "")
        refused = await c.call_tool("rollback_run", {"run_id": out["run"]["id"]})
        assert refused.is_error


def test_cli_register_needs_the_servers_secret(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPUOPS_")}
    env["GPUOPS_DATABASE_URL"] = f"sqlite:///{tmp_path / 'cli.db'}"
    cmd = [sys.executable, "-m", "gpuops.cli", "register", "my-job"]
    refused = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert refused.returncode == 2
    assert "GPUOPS_INGEST_SECRET" in refused.stderr

    env["GPUOPS_INGEST_SECRET"] = "s" * 64
    env["GPUOPS_PUBLIC_INGEST_URL"] = "https://gpuops.example.com"
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    exports = dict(line.removeprefix("export ").split("=", 1) for line in done.stdout.splitlines())
    assert set(exports) == {"GPUOPS_RUN_ID", "GPUOPS_INGEST_URL", "GPUOPS_INGEST_TOKEN"}
    assert exports["GPUOPS_INGEST_URL"] == "https://gpuops.example.com"
    assert verify_ingest_token("s" * 64, exports["GPUOPS_RUN_ID"], exports["GPUOPS_INGEST_TOKEN"])
