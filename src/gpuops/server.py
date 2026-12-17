"""The MCP surface of gpuops: tools, resources and prompts.

This module is a thin adapter over `RunService`. Each tool runs the service call
in a worker thread, turns caller mistakes into `ToolError` (which the model
sees verbatim) and returns a typed model, so every tool has an outputSchema.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from mcp.server.subscriptions import InMemorySubscriptionBus, SubscriptionBus
from mcp_types import ToolAnnotations
from pydantic import Field

from . import __version__
from .backends import Backend, make_backend
from .config import Settings
from .db import Database
from .ingest import IngestAPI
from .models import (
    DetectionReport,
    FaultSpec,
    MetricsQuery,
    Run,
    RunList,
    RunStatus,
    TrainConfig,
    to_dict,
)
from .service import RunService, ServiceError
from .store import NotFound, RunStore

INSTRUCTIONS = """\
gpuops runs and operates ML training jobs. Typical loop:
1. launch_run starts a job and returns its run_id. Pass `fault` only to inject a failure on purpose.
2. get_run / list_runs report status. Metrics and logs are also readable as resources
   (run://{run_id}/metrics/{key}, run://{run_id}/logs) and can be watched with subscriptions/listen.
3. detect_anomalies runs deterministic checks (NaN, loss spikes and divergence, gradient spikes,
   throughput drops, stalls) and names the newest checkpoint saved before the first anomaly.
4. rollback_run starts a child run from that checkpoint, optionally with new hyperparameters
   (for example a lower lr). The parent is never modified; lineage links the two.
"""

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
WRITES = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=True)
FAULT_HELP = "Inject a failure on purpose, to test recovery. Leave empty for a normal run."
KEYS_HELP = "Metric names such as loss, grad_norm, lr, tokens_per_sec. Default: all of them."
CKPT_HELP = "Resume from this checkpoint. Default: the newest one saved before the first anomaly."
DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=True)


async def _call[T](fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    try:
        return await anyio.to_thread.run_sync(lambda: fn(*args, **kwargs))
    except (ServiceError, NotFound) as exc:
        raise ToolError(str(exc)) from exc


async def _read[T](fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    try:
        return await anyio.to_thread.run_sync(lambda: fn(*args, **kwargs))
    except (ServiceError, NotFound) as exc:
        raise ResourceError(str(exc)) from exc


class App:
    """Everything one gpuops process needs, wired together."""

    def __init__(
        self,
        settings: Settings,
        *,
        backend: Backend | None = None,
        db: Database | None = None,
        bus: SubscriptionBus | None = None,
    ) -> None:
        self.settings = settings
        self.db = db or Database(settings.database_url)
        self.db.migrate()
        self.store = RunStore(self.db)
        self.backend = backend or make_backend(settings)
        self.service = RunService(settings, self.store, self.backend)
        self.bus = bus or InMemorySubscriptionBus()
        self.ingest = IngestAPI(
            self.store, settings.ingest_secret, bus=self.bus, artifact_prefix=self.service.checkpoint_prefix
        )
        self.mcp = build_server(self.service, self.bus)


def build_server(service: RunService, bus: SubscriptionBus) -> MCPServer:
    mcp = MCPServer(
        "gpuops",
        title="gpuops",
        description="Launch, watch, diagnose and recover ML training runs.",
        instructions=INSTRUCTIONS,
        version=__version__,
        subscriptions=bus,
    )

    # -- tools -------------------------------------------------------------------

    @mcp.tool(annotations=WRITES)
    async def launch_run(
        name: Annotated[str, Field(description="A short human label for the run.", max_length=80)],
        config: Annotated[
            TrainConfig | None, Field(description="Hyperparameters. Defaults give a tiny CPU run.")
        ] = None,
        fault: Annotated[
            FaultSpec | None,
            Field(description=FAULT_HELP),
        ] = None,
    ) -> Run:
        """Start a training run on the configured backend. Returns the run, including its run_id."""
        return await _call(service.launch, name, config, fault)

    @mcp.tool(annotations=READ_ONLY)
    async def get_run(run_id: str) -> Run:
        """Current status of one run, refreshed from the backend, with its latest step and loss."""
        return await _call(service.get, run_id)

    @mcp.tool(annotations=READ_ONLY)
    async def list_runs(
        status: Annotated[list[RunStatus] | None, Field(description="Only runs in these states.")] = None,
        limit: Annotated[int, Field(ge=1, le=200)] = 20,
    ) -> RunList:
        """Recent runs, newest first."""
        return RunList(runs=await _call(service.list_runs, status, limit))

    @mcp.tool(annotations=DESTRUCTIVE)
    async def cancel_run(run_id: str) -> Run:
        """Stop a queued or running run. The job gets SIGTERM and saves a checkpoint if it can."""
        return await _call(service.cancel, run_id)

    @mcp.tool(annotations=READ_ONLY)
    async def query_metrics(
        run_id: str,
        keys: Annotated[list[str] | None, Field(description=KEYS_HELP)] = None,
        since: Annotated[int, Field(ge=0, description="Only steps after this one.")] = 0,
        limit: Annotated[int, Field(ge=1, le=5000, description="Max points per metric.")] = 500,
    ) -> MetricsQuery:
        """Step-indexed metric series for a run. Non-finite values come back as 'nan' or 'inf'."""
        return await _call(service.query_metrics, run_id, keys, since, limit)

    @mcp.tool(annotations=READ_ONLY)
    async def detect_anomalies(run_id: str) -> DetectionReport:
        """Check a run for NaN/Inf, loss spikes or divergence, gradient spikes, throughput drops and
        stalls. Also returns the newest checkpoint saved before the first anomaly."""
        return await _call(service.detect, run_id)

    @mcp.tool(annotations=WRITES)
    async def rollback_run(
        run_id: str,
        checkpoint_id: Annotated[str | None, Field(description=CKPT_HELP)] = None,
        overrides: Annotated[
            dict[str, Any] | None,
            Field(
                description="Hyperparameters to change, e.g. {'lr': 0.001}. "
                "Allowed: lr, batch_size, grad_clip, weight_decay, max_steps, checkpoint_every, seed.",
            ),
        ] = None,
        cancel_parent: Annotated[bool, Field(description="Stop the parent first if it is still running.")] = True,
    ) -> Run:
        """Start a child run from a healthy checkpoint of `run_id`. The parent is left unchanged and
        the child records its lineage. Returns the new child run."""
        return await _call(service.rollback, run_id, checkpoint_id, overrides, cancel_parent)

    # -- resources -----------------------------------------------------------------

    @mcp.resource(
        "run://{run_id}/logs{?since,limit}",
        mime_type="application/json",
        description="Job output, paged by line. Pass next_since back as `since` to continue.",
    )
    async def run_logs(run_id: str, since: int = 0, limit: int = 200) -> dict:
        return to_dict(await _read(service.logs, run_id, since, limit))

    @mcp.resource(
        "run://{run_id}/metrics/{key}{?since}",
        mime_type="application/json",
        description="One metric series for a run, oldest step first.",
    )
    async def run_metric(run_id: str, key: str, since: int = 0) -> dict:
        query = await _read(service.query_metrics, run_id, [key], since, 5000)
        return to_dict(query.series[0])

    @mcp.resource("run://{run_id}/config", mime_type="application/json", description="Run configuration.")
    async def run_config(run_id: str) -> dict:
        run = await _read(service.get, run_id)
        return {
            "run_id": run.id,
            "config": to_dict(run.config),
            "fault": to_dict(run.fault) if run.fault else None,
            "parent_run_id": run.parent_run_id,
            "resume_checkpoint_id": run.resume_checkpoint_id,
        }

    @mcp.resource("run://{run_id}/checkpoints", mime_type="application/json", description="Checkpoints and lineage.")
    async def run_checkpoints(run_id: str) -> dict:
        return to_dict(await _read(service.checkpoints, run_id))

    @mcp.resource("cluster://queue", mime_type="application/json", description="Queued and running runs.")
    async def cluster_queue() -> dict:
        return to_dict(await _read(service.queue))

    # -- prompts ---------------------------------------------------------------------

    @mcp.prompt(name="triage-run", description="Work out what is wrong with a run and recover it.")
    def triage_run(run_id: str) -> str:
        return (
            f"Triage training run {run_id}.\n"
            f"1. Call get_run and read run://{run_id}/config.\n"
            f"2. Call detect_anomalies. If it reports nothing, read the tail of run://{run_id}/logs "
            "and say the run looks healthy.\n"
            "3. If there is an anomaly, explain the likely cause from the evidence (which metric, which "
            "step, how far from baseline) and what changed around that step.\n"
            "4. Propose a recovery: which checkpoint to resume from and which hyperparameters to change. "
            "Ask before calling rollback_run."
        )

    return mcp


@asynccontextmanager
async def serve_ingest(app: App) -> AsyncIterator[None]:
    """Run the ingest API on its own port inside the current event loop (used with stdio)."""
    import uvicorn
    from starlette.applications import Starlette

    server = uvicorn.Server(
        uvicorn.Config(
            Starlette(routes=app.ingest.routes()),
            host=app.settings.ingest_host,
            port=app.settings.ingest_port,
            log_level="warning",
            lifespan="off",
        )
    )
    async with anyio.create_task_group() as tg:
        tg.start_soon(server.serve)
        try:
            yield
        finally:
            server.should_exit = True
