"""End to end: real training jobs on the local backend, driven through MCP.

These start actual PyTorch processes, so they take a few seconds each. They are
the Phase 1 acceptance test: inject a fault, find it, roll back, recover.
"""

from __future__ import annotations

import json
import time

import anyio
import pytest
from mcp import Client

from gpuops.server import App, serve_ingest

pytest.importorskip("torch")
pytestmark = [pytest.mark.anyio, pytest.mark.torch]

FAST = {"max_steps": 150, "checkpoint_every": 25, "flush_every": 5, "lr": 0.003}


async def call(client: Client, tool: str, **args) -> dict:
    result = await client.call_tool(tool, args)
    assert not result.is_error, result.content[0].text
    return result.structured_content


async def wait_for(client: Client, run_id: str, timeout: float = 90.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = await call(client, "get_run", run_id=run_id)
        if run["status"] in ("succeeded", "failed", "cancelled"):
            return run
        await anyio.sleep(0.25)
    raise AssertionError(f"run {run_id} did not finish in {timeout}s")


@pytest.fixture
def real_app(settings, db):
    return App(settings, db=db)


async def test_lr_spike_is_detected_and_recovered_by_rollback(real_app, settings):
    async with serve_ingest(real_app), Client(real_app.mcp) as client:
        parent = await call(
            client,
            "launch_run",
            name="spike",
            config=FAST,
            fault={"kind": "lr_spike", "at_step": 80, "factor": 50},
        )
        parent = await wait_for(client, parent["id"])
        assert parent["status"] == "succeeded"
        assert parent["last_step"] == 150

        report = await call(client, "detect_anomalies", run_id=parent["id"])
        assert report["healthy"] is False
        assert report["anomalies"][0]["kind"] == "loss_divergence"
        assert 80 <= report["first_bad_step"] <= 82
        assert report["last_healthy_checkpoint"]["step"] == 75

        child = await call(client, "rollback_run", run_id=parent["id"], overrides={"lr": 0.001})
        assert child["parent_run_id"] == parent["id"]
        child = await wait_for(client, child["id"])
        assert child["status"] == "succeeded"

        # The child picked up at step 76 and finished healthier than the diverged parent.
        metrics = await call(client, "query_metrics", run_id=child["id"], keys=["loss"])
        steps = [p["step"] for p in metrics["series"][0]["points"]]
        assert steps[0] == 76 and steps[-1] == 150
        assert child["last_loss"] < parent["last_loss"]
        assert (await call(client, "detect_anomalies", run_id=child["id"]))["healthy"] is True

        ckpts = json.loads((await client.read_resource(f"run://{child['id']}/checkpoints")).contents[0].text)
        assert ckpts["lineage"] == [parent["id"], child["id"]]
        assert [c["step"] for c in ckpts["checkpoints"]] == [100, 125, 150]

    # Another replica pointed at the same database sees the same state: nothing lived in memory.
    other = App(settings, db=real_app.db)
    async with Client(other.mcp) as client:
        again = await call(client, "get_run", run_id=child["id"])
        assert again["status"] == "succeeded"


async def test_nan_fault_is_flagged_as_non_finite(real_app):
    async with serve_ingest(real_app), Client(real_app.mcp) as client:
        run = await call(
            client, "launch_run", name="nan", config={**FAST, "max_steps": 60}, fault={"kind": "nan", "at_step": 30}
        )
        await wait_for(client, run["id"])
        report = await call(client, "detect_anomalies", run_id=run["id"])
        kinds = {a["kind"] for a in report["anomalies"]}
        assert "non_finite" in kinds
        assert report["first_bad_step"] == 30
        assert report["last_healthy_checkpoint"]["step"] == 25


async def test_preemption_saves_a_checkpoint_and_is_reported(real_app):
    async with serve_ingest(real_app), Client(real_app.mcp) as client:
        run = await call(client, "launch_run", name="preempt", config=FAST, fault={"kind": "preemption", "at_step": 40})
        run = await wait_for(client, run["id"])
        assert run["status"] == "failed"
        assert run["exit_code"] == 143
        assert "preempted" in run["message"]
        ckpts = json.loads((await client.read_resource(f"run://{run['id']}/checkpoints")).contents[0].text)
        assert [c["step"] for c in ckpts["checkpoints"]] == [25, 39]

        logs = json.loads((await client.read_resource(f"run://{run['id']}/logs?limit=1000")).contents[0].text)
        assert any("received termination notice" in line for line in logs["lines"])
        assert logs["eof"] is True


async def test_cancel_stops_a_running_job(real_app):
    async with serve_ingest(real_app), Client(real_app.mcp) as client:
        run = await call(
            client, "launch_run", name="long", config={**FAST, "max_steps": 100000, "checkpoint_every": 1000}
        )
        deadline = time.monotonic() + 30
        while (await call(client, "get_run", run_id=run["id"]))["last_step"] is None:
            assert time.monotonic() < deadline
            await anyio.sleep(0.2)
        cancelled = await call(client, "cancel_run", run_id=run["id"])
        assert cancelled["status"] == "cancelled"
        await anyio.sleep(1.5)
        assert (await call(client, "get_run", run_id=run["id"]))["status"] == "cancelled"
