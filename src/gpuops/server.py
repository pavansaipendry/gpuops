"""The MCP surface of gpuops: tools, resources and prompts.

This module is a thin adapter over `RunService`. Each tool runs the service call
in a worker thread, turns caller mistakes into `ToolError` (which the model
sees verbatim) and returns a typed model, so every tool has an outputSchema.
"""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

import anyio
from mcp.server.auth.provider import TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import Context, MCPServer, RequestStateSecurity
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from mcp.server.mcpserver.resolve import Elicit, Resolve
from mcp.server.subscriptions import InMemorySubscriptionBus, SubscriptionBus
from mcp_types import ToolAnnotations
from pydantic import BaseModel, Field

from . import __version__
from .auth import SPEND, AccessDenied, JWTVerifier, Principal, current_principal
from .backends import Backend, make_backend
from .config import Settings
from .db import Database
from .diagnose.schema import DiagnosisResult
from .guards import ApprovalReplayGuard, ScopeGuard
from .ingest import IngestAPI
from .models import (
    Budget,
    CostEstimate,
    DetectionReport,
    ExternalRun,
    ExternalRunConfig,
    FaultSpec,
    FinetuneConfig,
    MetricsQuery,
    Run,
    RunList,
    RunStatus,
    TrainConfig,
    to_dict,
)
from .service import RunService, ServiceError
from .store import NotFound, RunStore
from .tasks import TasksExtension, TaskStore
from .telemetry import APPROVALS, DIAGNOSES, RUNS_STARTED, ToolMetrics, TracedBackend, observe_state

log = logging.getLogger("gpuops")

INSTRUCTIONS = """\
gpuops runs and operates ML training jobs. Typical loop:
1. launch_run starts a job and returns its run_id. Pass `fault` only to inject a failure on purpose.
2. get_run / list_runs report status. Metrics and logs are also readable as resources
   (run://{run_id}/metrics/{key}, run://{run_id}/logs) and can be watched with subscriptions/listen.
3. detect_anomalies runs deterministic checks (NaN, loss spikes and divergence, gradient spikes,
   throughput drops, stalls) and names the newest checkpoint saved before the first anomaly.
   diagnose_run goes one step further: it names the failure class, the step it began, the
   evidence and the single recovery action (for example rollback_and_lower_lr).
4. rollback_run starts a child run from that checkpoint, optionally with new hyperparameters
   (for example a lower lr). The parent is never modified; lineage links the two.
Runs on a paid resource class cost money. Call estimate_cost first. A launch whose worst-case
cost is above the approval threshold asks the user before it starts, and every launch must fit
the caller's budget (get_budget). Each run is stopped at a time cap so it cannot overspend.
A training job that gpuops did not launch can still be watched: register_run creates a run for it and
returns an ingest URL and token. The job reports through the gpuops reporter (callbacks for Hugging Face
Trainer and PyTorch Lightning, or plain Python), and get_run, query_metrics, detect_anomalies and
diagnose_run then work on it. gpuops cannot restart such a run, so rollback_run refuses it; cancel_run
asks the job to stop at its next report.
retrain_diagnoser fine-tunes the model behind diagnose_run on a cloud GPU backend (Modal). It goes
through the same estimate, approval, budget and time cap as any other launch; pass the same
`finetune` settings to estimate_cost to see the price first.
"""

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
WRITES = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=True)
FAULT_HELP = "Inject a failure on purpose, to test recovery. Leave empty for a normal run."
KEYS_HELP = "Metric names such as loss, grad_norm, lr, tokens_per_sec. Default: all of them."
CKPT_HELP = "Resume from this checkpoint. Default: the newest one saved before the first anomaly."
DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=True)


FINETUNE_HELP = "Retrain settings (epochs, lr, LoRA rank, base model). Defaults match the shipped model."
RETRAIN_CLASS_HELP = "GPU class from the price book, e.g. 'modal-l4x4' (4x L4, fastest) or 'modal-l4'."
CLASS_HELP = "Machine type from the price book, e.g. 'cpu' (free) or a GPU class. See cluster://resource-classes."


async def _call[T](fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    try:
        return await anyio.to_thread.run_sync(lambda: fn(*args, **kwargs))
    except (ServiceError, NotFound, AccessDenied) as exc:
        raise ToolError(str(exc)) from exc


async def _read[T](fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    try:
        return await anyio.to_thread.run_sync(lambda: fn(*args, **kwargs))
    except (ServiceError, NotFound, AccessDenied) as exc:
        raise ResourceError(str(exc)) from exc


class SpendApproval(BaseModel):
    """What the user is shown when a launch costs money. The amount is in the message, not
    in a field, so nothing the client sends back can change what was approved."""

    approve: bool = Field(description="Start this run and spend up to the amount shown.")


class _CannotAsk(SpendApproval):
    """The client has no way to show an approval prompt, so nothing can be approved."""

    approve: bool = False


def _can_elicit(ctx: Context[Any, Any]) -> bool:
    caps = ctx.client_capabilities
    elicitation = caps.elicitation if caps is not None else None
    return elicitation is not None and (elicitation.form is not None or elicitation.url is None)


def _money(usd: float) -> str:
    return f"${usd:,.2f}"


def _minutes(seconds: float) -> str:
    return f"{seconds / 60:.0f} min" if seconds >= 90 else f"{seconds:.0f} s"


def approval_message(what: str, est: CostEstimate) -> str:
    left = (
        f" {_money(est.budget_remaining_usd)} of your budget is left." if est.budget_remaining_usd is not None else ""
    )
    return (
        f"{what} on {est.resource_class} at {_money(est.hourly_usd)}/hour. "
        f"Expected about {_money(est.estimated_usd)} ({_minutes(est.estimated_seconds)}); "
        f"it is stopped at {_minutes(est.max_seconds)}, so it cannot cost more than {_money(est.max_usd)}.{left}"
    )


class App:
    """Everything one gpuops process needs, wired together."""

    def __init__(
        self,
        settings: Settings,
        *,
        backend: Backend | None = None,
        db: Database | None = None,
        bus: SubscriptionBus | None = None,
        token_verifier: TokenVerifier | None = None,
    ) -> None:
        self.settings = settings
        self.db = db or Database(settings.database_url)
        self.db.migrate()
        self.store = RunStore(self.db)
        self.backend = backend or make_backend(settings)
        # Spans around submit/cancel and trace context handed to the job; app.backend stays the raw one.
        self.service = RunService(settings, self.store, TracedBackend(self.backend))
        self.tasks = TaskStore(self.db)
        self.bus = bus or InMemorySubscriptionBus()
        self.ingest = IngestAPI(
            self.store, settings.ingest_secret, bus=self.bus, artifact_prefix=self.service.checkpoint_prefix
        )
        if token_verifier is None and settings.auth_issuer:
            token_verifier = JWTVerifier(
                issuer=settings.auth_issuer, audience=settings.auth_audience, jwks_url=settings.auth_jwks_url
            )
        self.auth_enabled = token_verifier is not None
        self.mcp = build_server(self, token_verifier)
        observe_state(self)

    @asynccontextmanager
    async def sweeper(self) -> AsyncIterator[None]:
        """Reconcile active runs in the background: enforces time caps and settles costs even when
        nobody is asking about a run."""

        async def loop() -> None:
            while True:
                await anyio.sleep(self.settings.sweep_seconds)
                try:
                    await anyio.to_thread.run_sync(self.service.sweep)
                except Exception:
                    log.exception("sweep failed")

        async with anyio.create_task_group() as tg:
            tg.start_soon(loop)
            try:
                yield
            finally:
                tg.cancel_scope.cancel()


def build_server(app: App, token_verifier: TokenVerifier | None = None) -> MCPServer:
    service = app.service
    settings = app.settings
    principal: Callable[[], Principal] = current_principal

    auth = None
    if token_verifier is not None:
        if not settings.auth_issuer:
            raise ValueError("auth needs GPUOPS_AUTH_ISSUER so clients can discover where to get a token")
        auth = AuthSettings(
            issuer_url=settings.auth_issuer,  # type: ignore[arg-type]
            resource_server_url=settings.public_url,  # type: ignore[arg-type]
            validate_token_resource=False,  # JWTVerifier checks the audience itself
        )
    state_security = RequestStateSecurity(keys=list(settings.state_keys)) if settings.state_keys else None

    mcp = MCPServer(
        "gpuops",
        title="gpuops",
        description="Launch, watch, diagnose and recover ML training runs.",
        instructions=INSTRUCTIONS,
        version=__version__,
        subscriptions=app.bus,
        auth=auth,
        token_verifier=token_verifier,
        request_state_security=state_security,
        extensions=[TasksExtension(service, app.tasks, principal)],
        middleware=[ScopeGuard(principal)],
    )
    # Outside the request-state boundary (index 0 is OpenTelemetry), so it sees sealed tokens.
    mcp.middleware.insert(1, ApprovalReplayGuard(app.db))
    # Right after the SDK's span, so it times everything the server does for a call.
    mcp.middleware.insert(1, ToolMetrics())

    # -- approval ----------------------------------------------------------------

    def ask(ctx: Context[Any, Any], what: str, est: CostEstimate) -> SpendApproval | Elicit[SpendApproval]:
        # Only ask when the answer could matter: a caller without gpu:spend, or a run that does
        # not fit the budget, is refused by the tool body whatever the user would say.
        if not est.needs_approval or not principal().has(SPEND) or est.within_budget is False:
            return SpendApproval(approve=True)
        if not _can_elicit(ctx):
            return _CannotAsk()
        return Elicit(approval_message(what, est), SpendApproval)

    async def approve_launch(
        ctx: Context[Any, Any], name: str, config: TrainConfig | None = None, resource_class: str = "cpu"
    ) -> SpendApproval | Elicit[SpendApproval]:
        try:
            est = await _call(service.estimate, config, resource_class, principal())
        except ToolError:
            return SpendApproval(approve=True)  # let the tool body report the real problem
        return ask(ctx, f"Launch '{name}'", est)

    async def approve_rollback(
        ctx: Context[Any, Any],
        run_id: str,
        checkpoint_id: str | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> SpendApproval | Elicit[SpendApproval]:
        caller = principal()
        try:
            config, rc, step = await _call(service.rollback_plan, run_id, checkpoint_id, overrides, caller)
            est = await _call(service.estimate, config, rc, caller, step)
        except ToolError:
            return SpendApproval(approve=True)
        return ask(ctx, f"Roll back run {run_id} from step {step}", est)

    async def approve_retrain(
        ctx: Context[Any, Any],
        name: str,
        finetune: FinetuneConfig | None = None,
        resource_class: str = "modal-l4x4",
    ) -> SpendApproval | Elicit[SpendApproval]:
        try:
            est = await _call(service.estimate, None, resource_class, principal(), 0, finetune or FinetuneConfig())
        except ToolError:
            return SpendApproval(approve=True)
        return ask(ctx, f"Retrain the diagnoser as '{name}'", est)

    async def approved_amount(
        approval: SpendApproval,
        config: TrainConfig | None,
        rc: str,
        step: int = 0,
        finetune: FinetuneConfig | None = None,
    ) -> float | None:
        est = await _call(service.estimate, config, rc, principal(), step, finetune)
        if est.needs_approval and principal().has(SPEND) and est.within_budget is not False:
            answer = (
                "cannot_ask" if isinstance(approval, _CannotAsk) else ("approved" if approval.approve else "declined")
            )
            APPROVALS.add(1, {"answer": answer, "resource_class": rc})
        if isinstance(approval, _CannotAsk):
            raise ToolError(
                f"This run can cost up to {_money(est.max_usd)}, which needs the user's approval, but this "
                "client cannot show an approval prompt (it does not support elicitation). Nothing was started."
            )
        if not approval.approve:
            raise ToolError("The user did not approve this spend, so nothing was started.")
        return est.max_usd if est.needs_approval else None

    # -- tools -------------------------------------------------------------------

    @mcp.tool(annotations=WRITES)
    async def launch_run(
        name: Annotated[str, Field(description="A short human label for the run.", max_length=80)],
        approval: Annotated[SpendApproval, Resolve(approve_launch)],
        config: Annotated[
            TrainConfig | None, Field(description="Hyperparameters. Defaults give a tiny CPU run.")
        ] = None,
        fault: Annotated[
            FaultSpec | None,
            Field(description=FAULT_HELP),
        ] = None,
        resource_class: Annotated[str, Field(description=CLASS_HELP)] = "cpu",
    ) -> Run:
        """Start a training run. Returns the run, including its run_id. Runs that cost money must fit
        the caller's budget, and above the approval threshold the user is asked first."""
        approved = await approved_amount(approval, config, resource_class)
        run = await _call(
            service.launch,
            name,
            config,
            fault,
            caller=principal(),
            resource_class=resource_class,
            approved_usd=approved,
        )
        RUNS_STARTED.add(1, {"kind": "launch", "resource_class": run.resource_class})
        return run

    @mcp.tool(annotations=WRITES)
    async def retrain_diagnoser(
        name: Annotated[str, Field(description="A short human label for the run.", max_length=80)],
        approval: Annotated[SpendApproval, Resolve(approve_retrain)],
        finetune: Annotated[FinetuneConfig | None, Field(description=FINETUNE_HELP)] = None,
        resource_class: Annotated[str, Field(description=RETRAIN_CLASS_HELP)] = "modal-l4x4",
    ) -> Run:
        """Fine-tune the model behind diagnose_run on a cloud GPU, then evaluate it and export it for
        Ollama. Costs money: call estimate_cost with the same `finetune` first. The run reports its
        training metrics like any other run and is stopped at its time cap."""
        finetune = finetune or FinetuneConfig()
        approved = await approved_amount(approval, None, resource_class, 0, finetune)
        run = await _call(
            service.launch_finetune,
            name,
            finetune,
            caller=principal(),
            resource_class=resource_class,
            approved_usd=approved,
        )
        RUNS_STARTED.add(1, {"kind": "retrain", "resource_class": run.resource_class})
        return run

    @mcp.tool(annotations=WRITES)
    async def register_run(
        name: Annotated[str, Field(description="A short human label for the run.", max_length=80)],
        config: Annotated[
            ExternalRunConfig | None,
            Field(description="Hyperparameters, if you know them. The reporter fills in what the framework exposes."),
        ] = None,
    ) -> ExternalRun:
        """Watch a training job that gpuops does not launch (your own machine, cluster or cloud). Returns a
        run plus the ingest URL and token the job reports with; export the `env` block where the job runs
        and add the gpuops reporter to the training code. Costs nothing: gpuops does not pay for the job."""
        registered = await _call(service.register_external, name, config, caller=principal())
        RUNS_STARTED.add(1, {"kind": "external", "resource_class": registered.run.resource_class})
        return registered

    @mcp.tool(annotations=READ_ONLY)
    async def get_run(run_id: str) -> Run:
        """Current status of one run, refreshed from the backend, with its latest step and loss."""
        return await _call(service.get, run_id, principal())

    @mcp.tool(annotations=READ_ONLY)
    async def list_runs(
        status: Annotated[list[RunStatus] | None, Field(description="Only runs in these states.")] = None,
        limit: Annotated[int, Field(ge=1, le=200)] = 20,
    ) -> RunList:
        """Recent runs you own (all runs for an admin), newest first."""
        return RunList(runs=await _call(service.list_runs, status, limit, principal()))

    @mcp.tool(annotations=DESTRUCTIVE)
    async def cancel_run(run_id: str) -> Run:
        """Stop a queued or running run. The job gets SIGTERM and saves a checkpoint if it can. A run that
        trains outside gpuops is marked cancelled and its reporter stops training at its next report."""
        return await _call(service.cancel, run_id, principal())

    @mcp.tool(annotations=READ_ONLY)
    async def estimate_cost(
        config: Annotated[TrainConfig | None, Field(description="Hyperparameters, as for launch_run.")] = None,
        resource_class: Annotated[str, Field(description=CLASS_HELP)] = "cpu",
        finetune: Annotated[
            FinetuneConfig | None, Field(description="Price a retrain_diagnoser run with these settings instead.")
        ] = None,
    ) -> CostEstimate:
        """Expected run time and cost, the worst case at the run's time cap, and whether it fits your
        budget and will need the user's approval."""
        return await _call(service.estimate, config, resource_class, principal(), 0, finetune)

    @mcp.tool(annotations=READ_ONLY)
    async def get_budget() -> Budget:
        """Your spending limit, what finished runs cost, and what running ones have reserved."""
        return await _call(service.budget, principal())

    @mcp.tool(annotations=WRITES)
    async def set_budget(
        subject: Annotated[str, Field(description="The caller's subject (the `sub` in their token).")],
        limit_usd: Annotated[float, Field(ge=0, le=100_000)],
    ) -> Budget:
        """Set someone's spending limit. Admin only."""
        return await _call(service.set_budget, principal(), subject, limit_usd)

    @mcp.tool(annotations=READ_ONLY)
    async def query_metrics(
        run_id: str,
        keys: Annotated[list[str] | None, Field(description=KEYS_HELP)] = None,
        since: Annotated[int, Field(ge=0, description="Only steps after this one.")] = 0,
        limit: Annotated[int, Field(ge=1, le=5000, description="Max points per metric.")] = 500,
    ) -> MetricsQuery:
        """Step-indexed metric series for a run. Non-finite values come back as 'nan' or 'inf'."""
        return await _call(service.query_metrics, run_id, keys, since, limit, principal())

    @mcp.tool(annotations=READ_ONLY)
    async def detect_anomalies(run_id: str) -> DetectionReport:
        """Check a run for NaN/Inf, loss spikes or divergence, gradient spikes, throughput drops and
        stalls. Also returns the newest checkpoint saved before the first anomaly."""
        return await _call(service.detect, run_id, principal())

    @mcp.tool(annotations=READ_ONLY)
    async def diagnose_run(run_id: str) -> DiagnosisResult:
        """Name what went wrong with a run (healthy, lr_spike, nan_loss, data_stall, oom, bad_shard or
        preemption), the step it started, the evidence from the run's own metrics and logs, and the
        one recovery action to take. Read-only: it never changes the run."""
        result = await _call(service.diagnose, run_id, principal())
        DIAGNOSES.add(
            1,
            {
                "failure_class": str(result.diagnosis.failure_class),
                "diagnosed_by": result.diagnosed_by,
                "fallback": result.fallback_reason is not None,
            },
        )
        return result

    @mcp.tool(annotations=WRITES)
    async def rollback_run(
        run_id: str,
        approval: Annotated[SpendApproval, Resolve(approve_rollback)],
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
        caller = principal()
        config, rc, step = await _call(service.rollback_plan, run_id, checkpoint_id, overrides, caller)
        approved = await approved_amount(approval, config, rc, step)
        child = await _call(
            service.rollback, run_id, checkpoint_id, overrides, cancel_parent, caller=caller, approved_usd=approved
        )
        RUNS_STARTED.add(1, {"kind": "rollback", "resource_class": child.resource_class})
        return child

    # -- resources -----------------------------------------------------------------

    @mcp.resource(
        "run://{run_id}/logs{?since,limit}",
        mime_type="application/json",
        description="Job output, paged by line. Pass next_since back as `since` to continue.",
    )
    async def run_logs(run_id: str, since: int = 0, limit: int = 200) -> dict:
        return to_dict(await _read(service.logs, run_id, since, limit, principal()))

    @mcp.resource(
        "run://{run_id}/metrics/{key}{?since}",
        mime_type="application/json",
        description="One metric series for a run, oldest step first.",
    )
    async def run_metric(run_id: str, key: str, since: int = 0) -> dict:
        query = await _read(service.query_metrics, run_id, [key], since, 5000, principal())
        return to_dict(query.series[0])

    @mcp.resource("run://{run_id}/config", mime_type="application/json", description="Run configuration.")
    async def run_config(run_id: str) -> dict:
        run = await _read(service.get, run_id, principal())
        return {
            "run_id": run.id,
            "config": to_dict(run.external) if run.external else to_dict(run.config),
            "fault": to_dict(run.fault) if run.fault else None,
            "parent_run_id": run.parent_run_id,
            "resume_checkpoint_id": run.resume_checkpoint_id,
        }

    @mcp.resource("run://{run_id}/checkpoints", mime_type="application/json", description="Checkpoints and lineage.")
    async def run_checkpoints(run_id: str) -> dict:
        return to_dict(await _read(service.checkpoints, run_id, principal()))

    @mcp.resource("cluster://queue", mime_type="application/json", description="Queued and running runs.")
    async def cluster_queue() -> dict:
        return to_dict(await _read(service.queue, principal()))

    @mcp.resource(
        "cluster://resource-classes", mime_type="application/json", description="Machine types and their prices."
    )
    async def resource_classes() -> dict:
        return {
            "backend": service.backend.name,
            "approval_threshold_usd": settings.approval_usd,
            "classes": [
                {**to_dict(rc), "available": service.backend.name in rc.backends} for rc in service.prices.values()
            ],
        }

    # -- prompts ---------------------------------------------------------------------

    @mcp.prompt(name="triage-run", description="Work out what is wrong with a run and recover it.")
    def triage_run(run_id: str) -> str:
        return (
            f"Triage training run {run_id}.\n"
            f"1. Call get_run and read run://{run_id}/config.\n"
            "2. Call diagnose_run. It names the failure class, the onset step, the evidence and the "
            "recommended action. Call detect_anomalies for the last healthy checkpoint.\n"
            "3. If the run is healthy, say so. Otherwise explain the cause from the evidence (which "
            "metric, which step, how far from baseline) and what changed around that step.\n"
            "4. Propose a recovery: which checkpoint to resume from and which hyperparameters to change. "
            "If the run used a paid resource class, call estimate_cost for the recovery too. "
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


LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})


class InsecureBind(RuntimeError):
    """Refused to serve HTTP beyond this machine with no sign-in."""


def http_app(app: App, host: str = "127.0.0.1") -> Any:
    """The Streamable HTTP ASGI app with the ingest routes mounted beside /mcp.

    Ingest routes carry their own per-run HMAC tokens, so they sit outside OAuth.
    """
    for route in app.ingest.routes():
        app.mcp.custom_route(route.path, methods=sorted(route.methods or []))(route.endpoint)
    return app.mcp.streamable_http_app(host=host)


async def serve_http(app: App, host: str, port: int, *, allow_insecure: bool = False, log_level: str = "info") -> None:
    """Serve MCP over HTTP with the cost sweeper running. Without sign-in every caller is the
    all-powerful local user, so that is only allowed on loopback unless explicitly asked for."""
    import uvicorn

    if not app.auth_enabled and host not in LOOPBACK and not allow_insecure:
        raise InsecureBind(
            f"refusing to serve on {host} without sign-in: anyone who can reach it could spend money. "
            "Set GPUOPS_AUTH_ISSUER, bind to 127.0.0.1, or pass --allow-insecure."
        )
    server = uvicorn.Server(uvicorn.Config(http_app(app, host), host=host, port=port, log_level=log_level))
    async with app.sweeper():
        await server.serve()
