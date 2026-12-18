"""The ingest API that training jobs report to.

Jobs push step metrics and checkpoint manifests here. Each request carries the
run's own ingest token, so a job can write to its run and nothing else, and no
job ever holds database credentials.

    POST /v1/runs/{run_id}/metrics      {"points": [{"step": 1, "metrics": {"loss": 2.1}}]}
    POST /v1/runs/{run_id}/checkpoints  {"step": 50, "loss": 1.7, "uri": "...", "sha256": "...", "size_bytes": 1}
    GET  /healthz
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any

import anyio
from mcp.server.subscriptions import ResourceUpdated, SubscriptionBus
from pydantic import BaseModel, Field, ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .store import NotFound, RunStore
from .telemetry import INGESTED, ingest_span
from .tokens import verify_ingest_token

MAX_BODY_BYTES = 2_000_000
MAX_POINTS = 5_000


class MetricBatchPoint(BaseModel):
    step: int = Field(ge=0)
    metrics: dict[str, float]


class MetricBatch(BaseModel):
    points: list[MetricBatchPoint] = Field(max_length=MAX_POINTS)


class CheckpointManifest(BaseModel):
    step: int = Field(ge=0)
    loss: float | None = None
    uri: str = Field(max_length=2048)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)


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
        ]

    async def healthz(self, request: Request) -> Response:
        return JSONResponse({"ok": True})

    async def _authorise(self, request: Request) -> tuple[str, Any] | Response:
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
            await anyio.to_thread.run_sync(self.store.get_run, run_id)
        except NotFound:
            return JSONResponse({"error": "unknown run"}, status_code=404)
        return run_id, data

    async def _publish(self, *uris: str) -> None:
        if self.bus is None:
            return
        for uri in uris:
            await self.bus.publish(ResourceUpdated(uri=uri))

    async def metrics(self, request: Request) -> Response:
        auth = await self._authorise(request)
        if isinstance(auth, Response):
            return auth
        run_id, data = auth
        try:
            batch = MetricBatch.model_validate(data)
        except ValidationError as exc:
            return JSONResponse({"error": exc.errors(include_url=False)}, status_code=422)
        rows = [(p.step, key, value) for p in batch.points for key, value in p.metrics.items()]
        with ingest_span("ingest.metrics", request.headers, run_id) as span:
            count = await anyio.to_thread.run_sync(self.store.add_metrics, run_id, rows)
            span.set_attribute("gpuops.points", count)
        INGESTED.add(count)
        keys = sorted({key for _, key, _ in rows})
        await self._publish(*(f"run://{run_id}/metrics/{k}" for k in keys))
        return JSONResponse({"accepted": count})

    async def checkpoints(self, request: Request) -> Response:
        auth = await self._authorise(request)
        if isinstance(auth, Response):
            return auth
        run_id, data = auth
        try:
            manifest = CheckpointManifest.model_validate(data)
        except ValidationError as exc:
            return JSONResponse({"error": exc.errors(include_url=False)}, status_code=422)
        if self.artifact_prefix is not None:
            prefix = self.artifact_prefix(run_id).rstrip("/") + "/"
            if not manifest.uri.startswith(prefix) or ".." in manifest.uri:
                return JSONResponse({"error": f"checkpoint URI must be under {prefix}"}, status_code=422)
        with ingest_span("ingest.checkpoint", request.headers, run_id) as span:
            ckpt = await anyio.to_thread.run_sync(lambda: self.store.add_checkpoint(run_id, **manifest.model_dump()))
            span.set_attribute("gpuops.step", manifest.step)
        await self._publish(f"run://{run_id}/checkpoints")
        return JSONResponse({"id": ckpt.id})
