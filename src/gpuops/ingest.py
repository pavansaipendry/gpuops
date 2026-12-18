"""The ingest API that training jobs report to.

Jobs push step metrics and checkpoint manifests here. Each request carries the
run's own ingest token, so a job can write to its run and nothing else, and no
job ever holds database credentials.

    POST /v1/runs/{run_id}/metrics      {"points": [{"step": 1, "metrics": {"loss": 2.1}}]}
    POST /v1/runs/{run_id}/checkpoints  {"step": 50, "loss": 1.7, "uri": "...", "sha256": "...", "size_bytes": 1}
    GET  /healthz

Runs that train outside gpuops (`register_run`) have no backend to ask, so they
also report their own state and output:

    POST /v1/runs/{run_id}/status       {"state": "running", "config": {"lr": 0.0003}}
    POST /v1/runs/{run_id}/logs         {"lines": ["Traceback (most recent call last):", "..."]}

Every write answers with the run's current status, so a run someone cancelled
learns it at its next report and can stop itself.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any, Literal

import anyio
from mcp.server.subscriptions import ResourceUpdated, SubscriptionBus
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .models import EXTERNAL_BACKEND, ExternalRunConfig, Run, RunStatus
from .store import NotFound, RunStore
from .telemetry import INGESTED, ingest_span
from .tokens import verify_ingest_token

MAX_BODY_BYTES = 2_000_000
MAX_POINTS = 5_000
MAX_LOG_LINES = 1_000
MAX_LOG_LINE_CHARS = 2_000
KEEP_LOG_LINES = 20_000
"""Log lines kept per external run. The diagnostician reads the tail, so the oldest lines go first."""


class MetricBatchPoint(BaseModel):
    step: int = Field(ge=0)
    metrics: dict[str, float]


class MetricBatch(BaseModel):
    points: list[MetricBatchPoint] = Field(max_length=MAX_POINTS)


class CheckpointManifest(BaseModel):
    step: int = Field(ge=0)
    loss: float | None = None
    uri: str = Field(min_length=1, max_length=2048)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)


class ExternalCheckpointManifest(CheckpointManifest):
    """A checkpoint of a run gpuops did not launch. gpuops never loads it (such runs cannot be rolled
    back here), so it may live anywhere, and a hash is optional: hashing a multi-gigabyte checkpoint
    directory on every save is not worth it for a pointer."""

    sha256: str = Field(default="", pattern=r"^([0-9a-f]{64})?$")
    size_bytes: int = Field(default=0, ge=0)


class StatusReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: Literal["running", "succeeded", "failed"]
    exit_code: int | None = Field(default=None, ge=-255, le=255)
    message: str | None = Field(default=None, max_length=500)
    config: ExternalRunConfig | None = None


class LogBatch(BaseModel):
    lines: list[str] = Field(max_length=MAX_LOG_LINES)


def _parse_constant(token: str) -> float:
    # Python's json writes NaN / Infinity, which is exactly what a diverging run produces.
    return {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}[token]


class IngestAPI:
    def __init__(
        self,
        store: RunStore,
        secret: str,
        bus: SubscriptionBus | None = None,
        artifact_prefix: Callable[[str], str] | None = None,
    ) -> None:
        self.store = store
        self.secret = secret
        self.bus = bus
        self.artifact_prefix = artifact_prefix

    def routes(self) -> list[Route]:
        return [
            Route("/healthz", self.healthz, methods=["GET"]),
            Route("/v1/runs/{run_id}/metrics", self.metrics, methods=["POST"]),
            Route("/v1/runs/{run_id}/checkpoints", self.checkpoints, methods=["POST"]),
            Route("/v1/runs/{run_id}/status", self.status, methods=["POST"]),
            Route("/v1/runs/{run_id}/logs", self.logs, methods=["POST"]),
        ]

    async def healthz(self, request: Request) -> Response:
        return JSONResponse({"ok": True})

    async def _authorise(self, request: Request) -> tuple[Run, Any] | Response:
        run_id = request.path_params["run_id"]
        auth = request.headers.get("authorization", "")
        token = auth.removeprefix("Bearer ").strip()
        if not token or not verify_ingest_token(self.secret, run_id, token):
            return JSONResponse({"error": "invalid ingest token for this run"}, status_code=401)
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            return JSONResponse({"error": "body too large"}, status_code=413)
        try:
            data = json.loads(body, parse_constant=_parse_constant)
        except (ValueError, KeyError):
            return JSONResponse({"error": "body is not valid JSON"}, status_code=400)
        try:
            run = await anyio.to_thread.run_sync(self.store.get_run, run_id)
        except NotFound:
            return JSONResponse({"error": "unknown run"}, status_code=404)
        return run, data

    async def _external(self, request: Request) -> tuple[Run, Any] | Response:
        auth = await self._authorise(request)
        if isinstance(auth, Response):
            return auth
        if auth[0].backend != EXTERNAL_BACKEND:
            return JSONResponse(
                {"error": "only runs registered with register_run report their own status and logs"}, status_code=409
            )
        return auth

    async def _reporting(self, run: Run) -> RunStatus:
        """The status to answer with, after moving a registered run that has just checked in to running."""
        if run.backend == EXTERNAL_BACKEND and run.status == RunStatus.QUEUED:
            if await anyio.to_thread.run_sync(self.store.mark_reporting, run.id):
                return RunStatus.RUNNING
            return (await anyio.to_thread.run_sync(self.store.get_run, run.id)).status
        return run.status

    async def _publish(self, *uris: str) -> None:
        if self.bus is None:
            return
        for uri in uris:
            await self.bus.publish(ResourceUpdated(uri=uri))

    async def metrics(self, request: Request) -> Response:
        auth = await self._authorise(request)
        if isinstance(auth, Response):
            return auth
        run, data = auth
        run_id = run.id
        try:
            batch = MetricBatch.model_validate(data)
        except ValidationError as exc:
            return JSONResponse({"error": exc.errors(include_url=False)}, status_code=422)
        rows = [(p.step, key, value) for p in batch.points for key, value in p.metrics.items()]
        with ingest_span("ingest.metrics", request.headers, run_id) as span:
            count = await anyio.to_thread.run_sync(self.store.add_metrics, run_id, rows)
            span.set_attribute("gpuops.points", count)
        INGESTED.add(count)
        status = await self._reporting(run)
        keys = sorted({key for _, key, _ in rows})
        await self._publish(*(f"run://{run_id}/metrics/{k}" for k in keys))
        return JSONResponse({"accepted": count, "status": status.value})

    async def checkpoints(self, request: Request) -> Response:
        auth = await self._authorise(request)
        if isinstance(auth, Response):
            return auth
        run, data = auth
        run_id = run.id
        external = run.backend == EXTERNAL_BACKEND
        try:
            manifest = (ExternalCheckpointManifest if external else CheckpointManifest).model_validate(data)
        except ValidationError as exc:
            return JSONResponse({"error": exc.errors(include_url=False)}, status_code=422)
        # A launched run's checkpoints are what rollback resumes from, so they must sit under the run's
        # own prefix. An external run's are only pointers back into the owner's storage.
        if self.artifact_prefix is not None and not external:
            prefix = self.artifact_prefix(run_id).rstrip("/") + "/"
            if not manifest.uri.startswith(prefix) or ".." in manifest.uri:
                return JSONResponse({"error": f"checkpoint URI must be under {prefix}"}, status_code=422)
        with ingest_span("ingest.checkpoint", request.headers, run_id) as span:
            ckpt = await anyio.to_thread.run_sync(lambda: self.store.add_checkpoint(run_id, **manifest.model_dump()))
            span.set_attribute("gpuops.step", manifest.step)
        status = await self._reporting(run)
        await self._publish(f"run://{run_id}/checkpoints")
        return JSONResponse({"id": ckpt.id, "status": status.value})

    async def status(self, request: Request) -> Response:
        auth = await self._external(request)
        if isinstance(auth, Response):
            return auth
        run, data = auth
        try:
            report = StatusReport.model_validate(data)
        except ValidationError as exc:
            return JSONResponse({"error": exc.errors(include_url=False)}, status_code=422)

        def apply() -> Run:
            if report.config is not None:
                self.store.update_external_config(run.id, report.config)
            self.store.mark_reporting(run.id)
            if report.state != "running":
                # Terminal states are sticky: a run someone cancelled stays cancelled whatever it says next.
                self.store.set_status(
                    run.id, RunStatus(report.state), exit_code=report.exit_code, message=report.message
                )
            return self.store.get_run(run.id)

        with ingest_span("ingest.status", request.headers, run.id) as span:
            current = await anyio.to_thread.run_sync(apply)
            span.set_attribute("gpuops.state", report.state)
        return JSONResponse({"status": current.status.value})

    async def logs(self, request: Request) -> Response:
        auth = await self._external(request)
        if isinstance(auth, Response):
            return auth
        run, data = auth
        try:
            batch = LogBatch.model_validate(data)
        except ValidationError as exc:
            return JSONResponse({"error": exc.errors(include_url=False)}, status_code=422)
        lines = [line.rstrip()[:MAX_LOG_LINE_CHARS] for line in batch.lines]
        lines = [line for line in lines if line]
        with ingest_span("ingest.logs", request.headers, run.id) as span:
            if lines:
                await anyio.to_thread.run_sync(lambda: self.store.add_logs(run.id, lines, keep=KEEP_LOG_LINES))
            span.set_attribute("gpuops.lines", len(lines))
        status = await self._reporting(run)
        if lines:
            await self._publish(f"run://{run.id}/logs")
        return JSONResponse({"accepted": len(lines), "status": status.value})
