"""Traces and metrics: one trace from the agent's tool call through the backend to the job's
ingest calls, and the numbers the dashboards read."""

from __future__ import annotations

import httpx
import pytest
from mcp import Client
from opentelemetry import metrics, trace
from starlette.applications import Starlette

from gpuops import telemetry
from gpuops.job.client import IngestClient
from gpuops.tokens import ingest_token

sdk_trace = pytest.importorskip("opentelemetry.sdk.trace")
from opentelemetry.sdk.metrics import MeterProvider  # noqa: E402
from opentelemetry.sdk.metrics.export import InMemoryMetricReader  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402

pytestmark = pytest.mark.anyio

FAST = {"max_steps": 150, "checkpoint_every": 25}


@pytest.fixture(scope="session")
def otel():
    """In-memory exporters, installed once: the global providers can only be set once a process."""
    spans = InMemorySpanExporter()
    provider = sdk_trace.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    trace.set_tracer_provider(provider)
    reader = InMemoryMetricReader()
    metrics.set_meter_provider(MeterProvider(metric_readers=[reader]))
    if not isinstance(trace.get_tracer_provider(), sdk_trace.TracerProvider):
        pytest.skip("another tracer provider was installed first")
    return spans, reader


@pytest.fixture
def spans(otel):
    exporter, _ = otel
    exporter.clear()
    return exporter


def points(reader: InMemoryMetricReader, name: str) -> list:
    data = reader.get_metrics_data()
    out = []
    for rm in data.resource_metrics if data else []:
        for sm in rm.scope_metrics:
            for m in sm.metrics:
                if m.name == name:
                    out.extend(m.data.data_points)
    return out


def ingest_client(app) -> httpx.AsyncClient:
    asgi = Starlette(routes=app.ingest.routes())
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="http://ingest")


async def test_one_trace_from_tool_call_to_the_jobs_metrics(app, fake_backend, settings, spans):
    async with Client(app.mcp) as client:
        result = await client.call_tool("launch_run", {"name": "traced", "config": FAST})
        assert not result.is_error, result.content[0].text
    run_id = result.structured_content["id"]

    by_name = {s.name: s for s in spans.get_finished_spans()}
    tool, submit = by_name["tools/call launch_run"], by_name["backend.submit"]
    assert submit.context.trace_id == tool.context.trace_id
    assert submit.parent is not None
    assert submit.attributes["gpuops.run_id"] == run_id
    assert submit.attributes["gpuops.backend"] == "fake"

    # The job was handed the trace, next to its ingest token.
    env = fake_backend.submitted[-1].env
    assert env["GPUOPS_INGEST_TOKEN"] == ingest_token(settings.ingest_secret, run_id)
    version, trace_id, span_id, _ = env["TRACEPARENT"].split("-")
    assert int(trace_id, 16) == submit.context.trace_id
    assert int(span_id, 16) == submit.context.span_id

    # The job sends it back with its metrics, and the ingest span joins the same trace.
    headers = {"Authorization": f"Bearer {env['GPUOPS_INGEST_TOKEN']}", "traceparent": env["TRACEPARENT"]}
    async with ingest_client(app) as http:
        resp = await http.post(
            f"/v1/runs/{run_id}/metrics", json={"points": [{"step": 1, "metrics": {"loss": 3.0}}]}, headers=headers
        )
    assert resp.status_code == 200
    ingest = next(s for s in spans.get_finished_spans() if s.name == "ingest.metrics")
    assert ingest.context.trace_id == tool.context.trace_id
    assert ingest.parent.span_id == submit.context.span_id
    assert ingest.attributes["gpuops.points"] == 1


async def test_ingest_without_trace_context_starts_its_own_trace(app, spans):
    async with Client(app.mcp) as client:
        run = (await client.call_tool("launch_run", {"name": "x", "config": FAST})).structured_content
    token = ingest_token(app.settings.ingest_secret, run["id"])
    async with ingest_client(app) as http:
        resp = await http.post(
            f"/v1/runs/{run['id']}/metrics",
            json={"points": [{"step": 1, "metrics": {"loss": 3.0}}]},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert resp.status_code == 200
    ingest = next(s for s in spans.get_finished_spans() if s.name == "ingest.metrics")
    assert ingest.parent is None


async def test_cancel_is_traced(app, spans):
    async with Client(app.mcp) as client:
        run = (await client.call_tool("launch_run", {"name": "x", "config": FAST})).structured_content
        result = await client.call_tool("cancel_run", {"run_id": run["id"]})
        assert not result.is_error, result.content[0].text
    cancel = next(s for s in spans.get_finished_spans() if s.name == "backend.cancel")
    tool = next(s for s in spans.get_finished_spans() if s.name == "tools/call cancel_run")
    assert cancel.context.trace_id == tool.context.trace_id


async def test_tool_metrics_count_outcomes_and_latency(app, otel):
    _, reader = otel
    reader.get_metrics_data()  # start from a fresh collection

    def count(tool: str, outcome: str) -> int:
        return sum(
            p.value
            for p in points(reader, "gpuops.tool.calls")
            if p.attributes.get("tool") == tool and p.attributes.get("outcome") == outcome
        )

    before_ok, before_err = count("get_budget", "ok"), count("get_run", "tool_error")
    async with Client(app.mcp) as client:
        await client.call_tool("get_budget", {})
        bad = await client.call_tool("get_run", {"run_id": "run-0000000000"})
        assert bad.is_error
        await client.call_tool("launch_run", {"name": "x", "config": FAST})
    assert count("get_budget", "ok") == before_ok + 1
    assert count("get_run", "tool_error") == before_err + 1

    durations = [p for p in points(reader, "gpuops.tool.duration") if p.attributes.get("tool") == "get_budget"]
    assert durations and durations[0].count >= 1
    assert tuple(durations[0].explicit_bounds) == telemetry.LATENCY_BUCKETS  # seconds, not the default ms buckets

    started = [p for p in points(reader, "gpuops.runs.started") if p.attributes.get("kind") == "launch"]
    assert sum(p.value for p in started) >= 1

    # The state gauges read the database this app uses.
    runs = points(reader, "gpuops.runs")
    assert any(p.attributes.get("status") in ("running", "queued") and p.value >= 1 for p in runs), runs
    # Every status of every class is reported, zeros included, so a finished series drops to 0.
    by_key = {(p.attributes["status"], p.attributes["resource_class"]): p.value for p in runs}
    assert by_key[("failed", "cpu")] == 0
    budget = {(p.attributes["subject"], p.attributes["kind"]): p.value for p in points(reader, "gpuops.budget.usd")}
    assert any(kind == "limit" for _, kind in budget)


def test_job_sends_the_trace_back(monkeypatch):
    seen: list[httpx.Request] = []
    tp = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    monkeypatch.setenv("TRACEPARENT", tp)
    monkeypatch.setenv("TRACESTATE", "vendor=1")
    client = IngestClient("http://ingest", "run-abc", "tok", retries=1)
    client._http = httpx.Client(
        headers=client._http.headers,
        transport=httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200, json={})),
    )
    client.metric(1, {"loss": 1.0})
    client.flush()
    assert seen[0].headers["traceparent"] == tp
    assert seen[0].headers["tracestate"] == "vendor=1"
    assert seen[0].headers["authorization"] == "Bearer tok"


def test_job_without_trace_sends_no_header(monkeypatch):
    monkeypatch.delenv("TRACEPARENT", raising=False)
    client = IngestClient("http://ingest", "run-abc", "tok", retries=1)
    assert "traceparent" not in client._http.headers


def test_traced_backend_passes_everything_through(fake_backend):
    traced = telemetry.TracedBackend(fake_backend)
    assert traced.name == "fake"
    assert traced.inner is fake_backend
    assert traced.cancelled is fake_backend.cancelled  # backend-specific attributes still reachable


def test_setup_is_off_without_an_endpoint(monkeypatch):
    for key in (
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
    ):
        monkeypatch.delenv(key, raising=False)
    assert telemetry.enabled_by_env() is False
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
    assert telemetry.enabled_by_env() is True
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    assert telemetry.enabled_by_env() is False
