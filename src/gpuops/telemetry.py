"""Traces and metrics for gpuops, through OpenTelemetry. Off unless an OTLP endpoint is set.

    pip install "gpuops[otel]"
    export OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318      # an OpenTelemetry Collector
    gpuops serve --transport http

The MCP SDK already opens a server span for every request and continues the caller's trace
when the request carries W3C trace context in `_meta`. gpuops adds to that:

- a span around every backend submit and cancel, with the run and backend on it;
- the trace context handed to the training job (TRACEPARENT), which sends it back on every
  ingest call, so a trace runs agent -> tool call -> backend submit -> the job's metrics and
  checkpoints arriving;
- metrics for dashboards: tool latency and errors, runs started, diagnoses by class and by who
  answered, approvals, and from the database, runs by status and each caller's budget.

Without the SDK installed or an endpoint set, every call here is a cheap no-op.
"""

from __future__ import annotations

import logging
import os
import socket
import time
import weakref
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from opentelemetry import metrics, propagate, trace
from opentelemetry.metrics import CallbackOptions, Observation
from opentelemetry.trace import Span, SpanKind

from . import __version__
from .backends.base import Backend, JobSpec, JobStatus, LogChunk
from .models import RunStatus

if TYPE_CHECKING:
    from .server import App

log = logging.getLogger("gpuops")

tracer = trace.get_tracer("gpuops", __version__)
meter = metrics.get_meter("gpuops", __version__)

# Seconds, from a quick read (a few ms) to a launch that waits on a slow backend.
LATENCY_BUCKETS = (0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
TOOL_DURATION = meter.create_histogram(
    "gpuops.tool.duration",
    unit="s",
    description="Time to answer one MCP tool call, as the server saw it.",
    explicit_bucket_boundaries_advisory=list(LATENCY_BUCKETS),
)
TOOL_CALLS = meter.create_counter("gpuops.tool.calls", description="MCP tool calls, by tool and outcome.")
RUNS_STARTED = meter.create_counter("gpuops.runs.started", description="Runs started, by kind and resource class.")
DIAGNOSES = meter.create_counter("gpuops.diagnoses", description="diagnose_run answers, by class and by who answered.")
APPROVALS = meter.create_counter("gpuops.approvals", description="Spend approvals asked, by the user's answer.")
INGESTED = meter.create_counter("gpuops.ingest.points", description="Metric points received from training jobs.")

_configured = False


def enabled_by_env() -> bool:
    keys = ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT")
    return any(os.environ.get(k) for k in keys) and os.environ.get("OTEL_SDK_DISABLED", "").lower() != "true"


def setup(service_name: str = "gpuops", *, export_seconds: float = 10.0) -> bool:
    """Install the SDK's providers with OTLP/HTTP exporters. Returns whether telemetry is on.

    Reads the standard OTEL_* variables, so the endpoint, headers and service name can all be
    set the usual way. GPUOPS_REPLICA names this process in a multi-replica deploy.
    """
    global _configured
    if _configured:
        return True
    if not enabled_by_env():
        return False
    try:
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        log.warning("OTEL_EXPORTER_OTLP_ENDPOINT is set but the SDK is missing: pip install 'gpuops[otel]'")
        return False

    resource = Resource.create(
        {
            "service.name": os.environ.get("OTEL_SERVICE_NAME", service_name),
            "service.version": __version__,
            "service.instance.id": os.environ.get("GPUOPS_REPLICA") or socket.gethostname(),
        }
    )
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    reader = PeriodicExportingMetricReader(OTLPMetricExporter(), export_interval_millis=int(export_seconds * 1000))
    metrics.set_meter_provider(MeterProvider(resource=resource, metric_readers=[reader]))
    _configured = True
    log.info("telemetry: exporting traces and metrics over OTLP")
    return True


# -- the backend, traced ------------------------------------------------------------------------------


def trace_env() -> dict[str, str]:
    """The current trace context as environment variables a job can pass back (W3C traceparent)."""
    carrier: dict[str, str] = {}
    propagate.inject(carrier)
    env = {}
    if tp := carrier.get("traceparent"):
        env["TRACEPARENT"] = tp
    if ts := carrier.get("tracestate"):
        env["TRACESTATE"] = ts
    return env


class TracedBackend:
    """Wraps any backend: spans around submit and cancel, and the trace context handed to the job.

    status and logs are called on every get_run and by the sweeper, so they get no span of their
    own; they show up as time inside the tool call that made them. Anything else a backend offers
    passes straight through.
    """

    def __init__(self, inner: Backend) -> None:
        self._inner = inner
        self.name = inner.name

    @property
    def inner(self) -> Backend:
        return self._inner

    def submit(self, spec: JobSpec) -> str:
        with tracer.start_as_current_span(
            "backend.submit",
            kind=SpanKind.CLIENT,
            attributes={
                "gpuops.backend": self.name,
                "gpuops.run_id": spec.run_id,
                "gpuops.gpus": spec.gpus,
                "gpuops.max_seconds": spec.max_seconds or 0.0,
            },
        ) as span:
            ref = self._inner.submit(replace(spec, env={**spec.env, **trace_env()}))
            span.set_attribute("gpuops.backend_ref", ref)
            return ref

    def status(self, ref: str) -> JobStatus:
        return self._inner.status(ref)

    def logs(self, ref: str, since: int = 0, limit: int = 200) -> LogChunk:
        return self._inner.logs(ref, since, limit)

    def cancel(self, ref: str) -> None:
        with tracer.start_as_current_span(
            "backend.cancel", kind=SpanKind.CLIENT, attributes={"gpuops.backend": self.name, "gpuops.backend_ref": ref}
        ):
            self._inner.cancel(ref)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


@contextmanager
def ingest_span(name: str, headers: Mapping[str, str], run_id: str) -> Iterator[Span]:
    """A server span for one ingest call, continuing the trace the job was launched under."""
    parent = propagate.extract(headers)
    with tracer.start_as_current_span(
        name, context=parent, kind=SpanKind.SERVER, attributes={"gpuops.run_id": run_id}
    ) as span:
        yield span


# -- MCP middleware: tool latency and outcomes ----------------------------------------------------------


class ToolMetrics:
    """Records how long each tool call took and how it ended, and tags the SDK's span with the run."""

    async def __call__(self, ctx: Any, call_next: Any) -> Any:
        if ctx.method != "tools/call":
            return await call_next(ctx)
        params = ctx.params or {}
        tool = str(params.get("name", ""))
        args = params.get("arguments") or {}
        if isinstance(args, dict) and isinstance(args.get("run_id"), str):
            trace.get_current_span().set_attribute("gpuops.run_id", args["run_id"])
        start = time.perf_counter()
        outcome = "ok"
        try:
            result = await call_next(ctx)
        except BaseException:
            outcome = "protocol_error"
            raise
        else:
            is_error = getattr(result, "is_error", None)
            if is_error is None and isinstance(result, dict):
                is_error = result.get("isError")
            if is_error:
                outcome = "tool_error"
            return result
        finally:
            attrs = {"tool": tool, "outcome": outcome}
            TOOL_DURATION.record(time.perf_counter() - start, attrs)
            TOOL_CALLS.add(1, attrs)


# -- state gauges, read from the database ------------------------------------------------------------------

_app: weakref.ReferenceType[App] | None = None


def observe_state(app: App) -> None:
    """Point the state gauges at this app's database (the newest App in the process wins).

    The gauges read the shared database, so in a multi-replica deploy every replica reports the
    same numbers; dashboards take the max across replicas.
    """
    global _app
    _app = weakref.ref(app)


def _rows(sql: str) -> list[dict[str, Any]]:
    app = _app() if _app is not None else None
    if app is None:
        return []
    try:
        return app.db.fetchall(sql)
    except Exception:  # a closed or migrating database must not break the metrics export
        return []


def _observe_runs(_: CallbackOptions) -> Iterable[Observation]:
    app = _app() if _app is not None else None
    counts: dict[tuple[str, str], int] = {}
    # Report every status of every known class, zeros included: a series that just stops (the last
    # running run finished) would otherwise keep its old value in Prometheus for minutes.
    for rc in app.service.prices if app is not None else ():
        for status in RunStatus:
            counts[(status.value, rc)] = 0
    for r in _rows("SELECT status, resource_class, COUNT(*) AS n FROM runs GROUP BY status, resource_class"):
        counts[(r["status"], r["resource_class"])] = int(r["n"])
    return [Observation(n, {"status": status, "resource_class": rc}) for (status, rc), n in counts.items()]


def budget_rows() -> dict[str, dict[str, float]]:
    out = {
        r["subject"]: {"limit": float(r["limit_usd"]), "spent": 0.0, "held": 0.0}
        for r in _rows("SELECT subject, limit_usd FROM budgets")
    }
    for r in _rows("SELECT subject, kind, COALESCE(SUM(amount_usd), 0) AS total FROM ledger GROUP BY subject, kind"):
        row = out.setdefault(r["subject"], {"limit": 0.0, "spent": 0.0, "held": 0.0})
        total = float(r["total"])
        if r["kind"] == "charge":
            row["spent"] += total
        elif r["kind"] == "hold":
            row["held"] += total
        elif r["kind"] == "release":
            row["held"] -= total
    return out


def _observe_budgets(_: CallbackOptions) -> Iterable[Observation]:
    return [
        Observation(round(v, 6), {"subject": subject, "kind": kind})
        for subject, row in budget_rows().items()
        for kind, v in row.items()
    ]


meter.create_observable_gauge("gpuops.runs", [_observe_runs], description="Runs by status and resource class.")
meter.create_observable_gauge(
    "gpuops.budget.usd",
    [_observe_budgets],
    unit="USD",
    description="Each caller's limit, settled spend and held reserve.",
)
