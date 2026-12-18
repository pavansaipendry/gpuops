"""The MCP surface, exercised through a real client over the in-process transport."""

import json

import anyio
import httpx
import pytest
from mcp import Client
from starlette.applications import Starlette

from gpuops.tokens import ingest_token

from .conftest import SECRET
from .test_service import diverged_history

pytestmark = pytest.mark.anyio

TOOLS = {
    "launch_run",
    "get_run",
    "list_runs",
    "cancel_run",
    "register_run",
    "query_metrics",
    "detect_anomalies",
    "diagnose_run",
    "rollback_run",
    "retrain_diagnoser",
    "estimate_cost",
    "get_budget",
    "set_budget",
}


@pytest.fixture
async def client(app):
    async with Client(app.mcp) as c:
        yield c


async def test_tools_are_listed_with_schemas_and_hints(client):
    tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == TOOLS
    for tool in tools.values():
        assert tool.output_schema is not None, tool.name
        assert tool.description
    assert tools["get_run"].annotations.read_only_hint is True
    assert tools["detect_anomalies"].annotations.read_only_hint is True
    assert tools["cancel_run"].annotations.destructive_hint is True
    assert tools["launch_run"].annotations.read_only_hint is False
    # The approval is asked of the user, never filled in by the model.
    assert "approval" not in tools["launch_run"].input_schema["properties"]
    assert "approval" not in tools["rollback_run"].input_schema["properties"]
    assert "approval" not in tools["retrain_diagnoser"].input_schema["properties"]


async def test_speaks_the_2026_protocol(client):
    assert client.protocol_version == "2026-07-28"


async def test_launch_and_get(client, fake_backend):
    result = await client.call_tool("launch_run", {"name": "demo", "config": {"max_steps": 20}})
    assert not result.is_error
    run = result.structured_content
    assert run["status"] == "running"
    assert run["config"]["max_steps"] == 20

    fake_backend.finish(run["id"])
    got = await client.call_tool("get_run", {"run_id": run["id"]})
    assert got.structured_content["status"] == "succeeded"

    listed = await client.call_tool("list_runs", {"status": ["succeeded"]})
    assert [r["id"] for r in listed.structured_content["runs"]] == [run["id"]]


async def test_errors_reach_the_model_verbatim(client):
    result = await client.call_tool("get_run", {"run_id": "run-nope"})
    assert result.is_error
    assert "no run with id 'run-nope'" in result.content[0].text

    bad = await client.call_tool("launch_run", {"name": "x", "config": {"max_steps": 0}})
    assert bad.is_error


async def test_detect_and_rollback_over_mcp(app, client, fake_backend):
    launched = await client.call_tool("launch_run", {"name": "spiky", "config": {"max_steps": 100}})
    run_id = launched.structured_content["id"]
    diverged_history(app.service, run_id)

    report = (await client.call_tool("detect_anomalies", {"run_id": run_id})).structured_content
    assert report["healthy"] is False
    assert report["first_bad_step"] == 71
    assert report["last_healthy_checkpoint"]["step"] == 60

    child = await client.call_tool("rollback_run", {"run_id": run_id, "overrides": {"lr": 0.0005}})
    assert not child.is_error, child.content
    assert child.structured_content["parent_run_id"] == run_id
    assert child.structured_content["config"]["lr"] == 0.0005

    refused = await client.call_tool("rollback_run", {"run_id": run_id, "overrides": {"n_head": 4}})
    assert refused.is_error
    assert "cannot change" in refused.content[0].text


async def test_resources(app, client, fake_backend):
    run = app.service.launch("r")
    app.service.store.add_metrics(run.id, [(s, "loss", 3.0 - s / 10) for s in range(1, 6)])
    fake_backend.log_lines[f"fake-{run.id}"] = [f"line {i}" for i in range(10)]

    templates = {t.uri_template for t in (await client.list_resource_templates()).resource_templates}
    assert "run://{run_id}/logs{?since,limit}" in templates

    logs = json.loads((await client.read_resource(f"run://{run.id}/logs?since=3&limit=4")).contents[0].text)
    assert logs["lines"] == ["line 3", "line 4", "line 5", "line 6"]
    assert logs["next_since"] == 7

    series = json.loads((await client.read_resource(f"run://{run.id}/metrics/loss?since=2")).contents[0].text)
    assert [p["step"] for p in series["points"]] == [3, 4, 5]

    config = json.loads((await client.read_resource(f"run://{run.id}/config")).contents[0].text)
    assert config["config"]["max_steps"] == 300

    queue = json.loads((await client.read_resource("cluster://queue")).contents[0].text)
    assert [e["run_id"] for e in queue["active"]] == [run.id]


async def test_subscribers_hear_about_new_metrics(app, client):
    run = app.service.launch("r")
    uri = f"run://{run.id}/metrics/loss"
    ingest = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=Starlette(routes=app.ingest.routes())), base_url="http://ingest"
    )
    async with client.listen(resource_subscriptions=[uri]) as sub:
        await ingest.post(
            f"/v1/runs/{run.id}/metrics",
            json={"points": [{"step": 1, "metrics": {"loss": 2.5}}]},
            headers={"Authorization": f"Bearer {ingest_token(SECRET, run.id)}"},
        )
        with anyio.fail_after(5):
            async for event in sub:
                assert event.uri == uri
                break


async def test_triage_prompt(client):
    prompts = {p.name for p in (await client.list_prompts()).prompts}
    assert "triage-run" in prompts
    got = await client.get_prompt("triage-run", {"run_id": "run-123"})
    assert "detect_anomalies" in got.messages[0].content.text
