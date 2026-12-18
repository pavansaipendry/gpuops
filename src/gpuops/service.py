"""Run orchestration: the logic behind every MCP tool.

The service ties the store, a compute backend and the detector together. It is
plain synchronous Python with no MCP types in it, so it is easy to test and the
MCP layer stays a thin adapter.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import ValidationError

from .auth import LOCAL, SPEND, AccessDenied, Principal
from .backends import Backend, BackendError, JobSpec, JobState
from .budget import BudgetError, Ledger, estimate, estimate_finetune, load_price_book
from .config import Settings
from .detect import DetectorConfig, detect, first_bad_step
from .diagnose.ollama import Diagnoser, DiagnoserError, OllamaDiagnoser, modal_proxy_headers
from .diagnose.rules import RuleDiagnoser
from .diagnose.schema import ACTION_FOR, DiagnosisInput, DiagnosisResult
from .diagnose.targets import grounded
from .diagnose.window import build_input, render
from .models import (
    EXTERNAL_BACKEND,
    Budget,
    Checkpoint,
    CheckpointList,
    CostEstimate,
    DetectionReport,
    ExternalRun,
    ExternalRunConfig,
    FaultSpec,
    FinetuneConfig,
    LogPage,
    MetricSeries,
    MetricsQuery,
    QueueEntry,
    QueueView,
    ResourceClass,
    Run,
    RunStatus,
    TrainConfig,
    decode_value,
)
from .store import NotFound, RunStore
from .tokens import ingest_token

# Hyperparameters a rollback may change. Architecture fields are fixed by the checkpoint.
ROLLBACK_OVERRIDABLE = {"lr", "batch_size", "grad_clip", "weight_decay", "max_steps", "checkpoint_every", "seed"}

PREEMPTED_EXIT = 143  # 128 + SIGTERM
DIAGNOSIS_METRICS = ("loss", "grad_norm", "lr", "step_time", "tokens_per_sec")
MAX_DIAGNOSIS_LOG_LINES = 50_000


class ServiceError(ValueError):
    """A request the caller can fix; the message is shown to the model as-is."""


class ApprovalRequired(ServiceError):
    """A paid launch reached the service without an approval covering its cost."""


def _not_ours(run: Run) -> ServiceError:
    return ServiceError(
        f"run {run.id} trains outside gpuops, so gpuops cannot restart it. Resume it from your own checkpoint "
        "(detect_anomalies names the last healthy one) with the change diagnose_run recommends, and register "
        "the resumed job as a new run."
    )


def register_external_run(
    settings: Settings,
    store: RunStore,
    name: str,
    config: ExternalRunConfig | None = None,
    *,
    owner: str = LOCAL.subject,
    team: str | None = None,
) -> ExternalRun:
    """Create a run for a training job gpuops does not launch, and the token that job reports with.

    The run costs nothing here and has no time cap: gpuops is not paying for it and cannot stop the
    process. It starts queued, turns running on its first report, and finishes when the job says so
    (or when someone cancels it, which the job hears at its next report).
    """
    run = store.create_run(
        name=name,
        backend=EXTERNAL_BACKEND,
        config=TrainConfig(),
        owner=owner,
        team=team,
        resource_class=EXTERNAL_BACKEND,
        external=config or ExternalRunConfig(),
    )
    token = ingest_token(settings.ingest_secret, run.id)
    url = settings.external_ingest_url
    return ExternalRun(
        run=run,
        ingest_url=url,
        ingest_token=token,
        env={"GPUOPS_RUN_ID": run.id, "GPUOPS_INGEST_URL": url, "GPUOPS_INGEST_TOKEN": token},
    )


class RunService:
    """Every public method takes the `caller`. Callers see and change only their own runs
    unless they hold the admin scope. Someone else's run reads as not found, so run ids
    cannot be probed."""

    def __init__(self, settings: Settings, store: RunStore, backend: Backend) -> None:
        self.settings = settings
        self.store = store
        self.backend = backend
        self.detector = DetectorConfig(stall_seconds=settings.stall_seconds)
        self.prices = load_price_book(settings.price_book)
        self.ledger = Ledger(store.db, settings.default_budget_usd)
        self.rules = RuleDiagnoser()
        self.diagnoser: Diagnoser | None = None
        if settings.diagnoser == "ollama":
            self.diagnoser = OllamaDiagnoser(
                settings.ollama_model,
                settings.ollama_url,
                timeout=settings.ollama_timeout,
                headers=modal_proxy_headers(),
            )
        elif settings.diagnoser != "rules":
            raise ValueError(f"unknown diagnoser {settings.diagnoser!r}; use 'rules' or 'ollama'")

    # -- access ----------------------------------------------------------------

    def _owned(self, run_id: str, caller: Principal) -> Run:
        run = self.store.get_run(run_id)
        if not caller.admin and run.owner != caller.subject:
            raise NotFound(f"no run with id {run_id!r}")
        return run

    def resource_class(self, name: str) -> ResourceClass:
        rc = self.prices.get(name)
        if rc is None:
            raise ServiceError(f"unknown resource class {name!r}; known: {sorted(self.prices)}")
        if self.backend.name not in rc.backends:
            raise ServiceError(
                f"resource class {name!r} runs on {rc.backends}, but this server uses the {self.backend.name} backend"
            )
        return rc

    # -- money -----------------------------------------------------------------

    def estimate(
        self,
        config: TrainConfig | None,
        resource_class: str = "cpu",
        caller: Principal = LOCAL,
        resume_step: int = 0,
        finetune: FinetuneConfig | None = None,
    ) -> CostEstimate:
        rc = self.resource_class(resource_class)
        est = self._estimate(rc, config, finetune, resume_step)
        if not rc.paid:
            return est
        budget = self.ledger.budget(caller.subject)
        return est.model_copy(
            update={"budget_remaining_usd": budget.remaining_usd, "within_budget": est.max_usd <= budget.remaining_usd}
        )

    def _estimate(
        self, rc: ResourceClass, config: TrainConfig | None, finetune: FinetuneConfig | None, resume_step: int = 0
    ) -> CostEstimate:
        if finetune is not None:
            try:
                return estimate_finetune(finetune, rc, approval_usd=self.settings.approval_usd)
            except ValueError as exc:
                raise ServiceError(str(exc)) from exc
        return estimate(config or TrainConfig(), rc, resume_step=resume_step, approval_usd=self.settings.approval_usd)

    def budget(self, caller: Principal, subject: str | None = None) -> Budget:
        subject = subject or caller.subject
        if subject != caller.subject and not caller.admin:
            raise AccessDenied("only an admin can read another caller's budget")
        return self.ledger.budget(subject)

    def set_budget(self, caller: Principal, subject: str, limit_usd: float) -> Budget:
        if not caller.admin:
            raise AccessDenied("only an admin can set budgets")
        if limit_usd < 0:
            raise ServiceError("limit_usd must be zero or more")
        return self.ledger.set_limit(subject, limit_usd)

    def _settle(self, run: Run) -> None:
        if run.status.terminal and run.max_usd > 0:
            rc = self.prices.get(run.resource_class)
            self.ledger.settle(run, rc.hourly_usd if rc else 0.0)

    # -- launching -----------------------------------------------------------

    def checkpoint_prefix(self, run_id: str) -> str:
        return self.settings.artifact_uri("runs", run_id)

    def _job_spec(self, run: Run, resume: Checkpoint | None) -> JobSpec:
        argv = self._finetune_argv(run) if run.finetune is not None else self._train_argv(run, resume)
        env = {"GPUOPS_INGEST_TOKEN": ingest_token(self.settings.ingest_secret, run.id)}
        rc = self.prices.get(run.resource_class)
        resources: dict[str, Any] = {}
        if rc is not None:
            resources = {
                "cpu": rc.cpu or "1",
                "memory": rc.memory or "1Gi",
                "gpus": rc.gpus,
                "accelerator": rc.accelerator,
            }
        return JobSpec(run_id=run.id, argv=argv, env=env, team=run.team, max_seconds=run.max_seconds, **resources)

    def _finetune_argv(self, run: Run) -> list[str]:
        """The diagnoser retrain, as `training/retrain_job.py` runs it inside the Modal job image."""
        ft = run.finetune
        assert ft is not None
        argv = [
            "{python}",
            "-u",
            "training/retrain_job.py",
            "--run-id",
            run.id,
            "--ingest-url",
            self.settings.ingest_url,
            "--model",
            ft.base_model,
            "--epochs",
            f"{ft.epochs:g}",
            "--lr",
            f"{ft.lr:g}",
            "--rank",
            str(ft.rank),
        ]
        if not ft.export_gguf:
            argv.append("--no-export")
        return argv

    def _train_argv(self, run: Run, resume: Checkpoint | None) -> list[str]:
        argv = [
            "{python}",
            "-u",
            "-m",
            "gpuops.job.train",
            "--run-id",
            run.id,
            "--config",
            run.config.model_dump_json(),
            "--checkpoint-prefix",
            self.checkpoint_prefix(run.id),
            "--ingest-url",
            self.settings.ingest_url,
        ]
        if run.fault is not None:
            argv += ["--fault", run.fault.model_dump_json()]
        if resume is not None:
            argv += ["--resume-from", resume.uri, "--resume-sha256", resume.sha256]
        return argv

    def _start(self, run: Run, resume: Checkpoint | None = None) -> Run:
        try:
            ref = self.backend.submit(self._job_spec(run, resume))
        except BackendError as exc:
            self.store.set_status(run.id, RunStatus.FAILED, message=str(exc))
            self._settle(self.store.get_run(run.id))
            raise ServiceError(f"the {self.backend.name} backend could not start the run: {exc}") from exc
        self.store.mark_started(run.id, ref)
        return self.reconcile(run.id)

    def launch(
        self,
        name: str,
        config: TrainConfig | None = None,
        fault: FaultSpec | None = None,
        *,
        caller: Principal = LOCAL,
        resource_class: str = "cpu",
        approved_usd: float | None = None,
    ) -> Run:
        config = config or TrainConfig()
        if config.n_embd % config.n_head:
            raise ServiceError("n_embd must be divisible by n_head")
        if fault is not None and fault.at_step > config.max_steps:
            raise ServiceError(f"fault.at_step ({fault.at_step}) is after max_steps ({config.max_steps})")
        est = self._check_spend(caller, config, resource_class, approved_usd)
        return self._create_and_start(
            caller,
            est,
            approved_usd,
            name=name,
            config=config,
            fault=fault,
        )

    def launch_finetune(
        self,
        name: str,
        finetune: FinetuneConfig | None = None,
        *,
        caller: Principal = LOCAL,
        resource_class: str = "modal-l4x4",
        approved_usd: float | None = None,
    ) -> Run:
        """Retrain the diagnostician on a GPU class: the same budget hold, approval and time cap as
        any other run. The job's training loss and test scores arrive as the run's metrics."""
        finetune = finetune or FinetuneConfig()
        if not getattr(self.backend, "can_finetune", False):
            raise ServiceError(
                f"the {self.backend.name} backend cannot retrain the diagnostician; "
                "run gpuops with GPUOPS_BACKEND=modal (see the README's Phase 4 section)"
            )
        est = self._check_spend(caller, TrainConfig(), resource_class, approved_usd, finetune=finetune)
        return self._create_and_start(caller, est, approved_usd, name=name, config=TrainConfig(), finetune=finetune)

    def _check_spend(
        self,
        caller: Principal,
        config: TrainConfig,
        resource_class: str,
        approved_usd: float | None,
        resume_step: int = 0,
        finetune: FinetuneConfig | None = None,
    ) -> CostEstimate:
        """The service's own guard, independent of whatever the MCP layer asked the user."""
        rc = self.resource_class(resource_class)
        est = self._estimate(rc, config, finetune, resume_step)
        if rc.paid and not caller.has(SPEND):
            raise AccessDenied(f"launching on {rc.name} costs money and needs the gpu:spend scope")
        if est.needs_approval and (approved_usd is None or approved_usd + 1e-9 < est.max_usd):
            raise ApprovalRequired(f"this run can cost up to ${est.max_usd:.2f} and has not been approved")
        return est

    def _create_and_start(
        self,
        caller: Principal,
        est: CostEstimate,
        approved_usd: float | None,
        resume: Checkpoint | None = None,
        **fields: Any,
    ) -> Run:
        try:
            with self.store.db.transaction():
                run = self.store.create_run(
                    backend=self.backend.name,
                    owner=caller.subject,
                    team=caller.team,
                    resource_class=est.resource_class,
                    estimate_usd=est.estimated_usd,
                    max_usd=est.max_usd,
                    max_seconds=est.max_seconds,
                    approved_usd=approved_usd,
                    **fields,
                )
                self.ledger.hold(caller.subject, run.id, est.max_usd)
        except BudgetError as exc:
            raise ServiceError(str(exc)) from exc
        return self._start(run, resume=resume)

    # -- runs that train elsewhere ---------------------------------------------

    def register_external(
        self, name: str, config: ExternalRunConfig | None = None, *, caller: Principal = LOCAL
    ) -> ExternalRun:
        return register_external_run(self.settings, self.store, name, config, owner=caller.subject, team=caller.team)

    # -- reading -------------------------------------------------------------

    def reconcile(self, run_id: str) -> Run:
        """Refresh a run's status from the backend, stop it at its time cap and settle its cost.

        Safe to call from any replica, any time: status changes are sticky once terminal and
        settling is idempotent.
        """
        run = self._refresh(run_id)
        if not run.status.terminal and self._over_time_cap(run):
            run = self._stop(run, "stopped at its time cap so it could not run past its budget")
        if run.status.terminal:
            self._settle(run)
        return run

    def _over_time_cap(self, run: Run) -> bool:
        return (
            run.max_seconds is not None
            and run.started_at is not None
            and (time.time() - run.started_at > run.max_seconds)
        )

    def _stop(self, run: Run, message: str) -> Run:
        ref = self.store.backend_ref(run.id)
        self.store.set_status(run.id, RunStatus.CANCELLED, message=message)
        if ref is not None:
            try:
                self.backend.cancel(ref)
            except BackendError as exc:
                self.store.set_status(run.id, RunStatus.CANCELLED, message=f"{message}; stopping failed: {exc}")
        return self.store.get_run(run.id)

    def sweep(self) -> int:
        """Reconcile every active run and every run still holding budget, whoever owns it.
        Returns how many were checked."""
        active = {r.id for r in self.store.list_runs(status=[RunStatus.QUEUED, RunStatus.RUNNING], limit=1000)}
        ids = active | set(self.ledger.unsettled())
        for run_id in ids:
            self.reconcile(run_id)
        return len(ids)

    def _refresh(self, run_id: str) -> Run:
        run = self.store.get_run(run_id)
        if run.status.terminal:
            return run
        ref = self.store.backend_ref(run_id)
        if ref is None:
            return run
        try:
            st = self.backend.status(ref)
        except BackendError as exc:
            return run.model_copy(update={"message": f"status unavailable: {exc}"})
        if st.state == JobState.RUNNING and run.status == RunStatus.QUEUED:
            self.store.set_status(run_id, RunStatus.RUNNING)
        elif st.state == JobState.SUCCEEDED:
            self.store.set_status(run_id, RunStatus.SUCCEEDED, exit_code=st.exit_code)
        elif st.state == JobState.FAILED:
            message = st.message
            if st.exit_code == PREEMPTED_EXIT and not message:
                message = "stopped by SIGTERM (preempted); a checkpoint was saved on the way out"
            elif st.exit_code is not None and not message:
                message = f"job exited with code {st.exit_code}"
            self.store.set_status(run_id, RunStatus.FAILED, exit_code=st.exit_code, message=message)
        return self.store.get_run(run_id)

    def get(self, run_id: str, caller: Principal = LOCAL) -> Run:
        self._owned(run_id, caller)
        return self.reconcile(run_id)

    def list_runs(self, status: list[RunStatus] | None = None, limit: int = 50, caller: Principal = LOCAL) -> list[Run]:
        owner = None if caller.admin else caller.subject
        runs = self.store.list_runs(status=status, limit=limit, owner=owner)
        return [self.reconcile(r.id) if not r.status.terminal else r for r in runs]

    def logs(self, run_id: str, since: int = 0, limit: int = 200, caller: Principal = LOCAL) -> LogPage:
        run = self._owned(run_id, caller)
        limit = max(1, min(limit, 1000))
        if run.backend == EXTERNAL_BACKEND:
            lines, next_since = self.store.read_logs(run_id, since=max(0, since), limit=limit)
            return LogPage(
                run_id=run_id, lines=lines, next_since=next_since, eof=run.status.terminal and len(lines) < limit
            )
        ref = self.store.backend_ref(run_id)
        if ref is None:
            return LogPage(run_id=run_id, lines=[], next_since=since, eof=False)
        chunk = self.backend.logs(ref, since=max(0, since), limit=limit)
        return LogPage(
            run_id=run_id,
            lines=chunk.lines,
            next_since=chunk.next_since,
            eof=chunk.finished and len(chunk.lines) < limit,
        )

    def query_metrics(
        self, run_id: str, keys: list[str] | None = None, since: int = 0, limit: int = 500, caller: Principal = LOCAL
    ) -> MetricsQuery:
        self._owned(run_id, caller)
        available = self.store.metric_keys(run_id)
        wanted = keys or available
        unknown = [k for k in wanted if k not in available]
        if unknown and available:
            raise ServiceError(f"unknown metric(s) {unknown}; this run has {available}")
        limit = max(1, min(limit, 5000))
        series = []
        for key in wanted:
            points, next_since = self.store.metric_series(run_id, key, since=since, limit=limit)
            series.append(MetricSeries(run_id=run_id, key=key, points=points, next_since=next_since))
        return MetricsQuery(run_id=run_id, series=series, keys_available=available)

    def checkpoints(self, run_id: str, caller: Principal = LOCAL) -> CheckpointList:
        self._owned(run_id, caller)
        return CheckpointList(
            run_id=run_id, checkpoints=self.store.list_checkpoints(run_id), lineage=self.store.lineage(run_id)
        )

    def queue(self, caller: Principal = LOCAL) -> QueueView:
        active = self.list_runs(status=[RunStatus.QUEUED, RunStatus.RUNNING], limit=200, caller=caller)
        return QueueView(
            backend=self.backend.name,
            active=[
                QueueEntry(run_id=r.id, name=r.name, status=r.status, backend=r.backend, created_at=r.created_at)
                for r in active
                if not r.status.terminal
            ],
        )

    # -- detection -------------------------------------------------------------

    def _series(self, run_id: str, key: str) -> list[tuple[int, float]]:
        out: list[tuple[int, float]] = []
        since = 0
        while True:
            points, next_since = self.store.metric_series(run_id, key, since=since, limit=5000)
            out += [(p.step, decode_value(p.value)) for p in points]  # type: ignore[misc]
            if next_since is None:
                return out
            since = next_since

    def detect(self, run_id: str, caller: Principal = LOCAL) -> DetectionReport:
        self._owned(run_id, caller)
        run = self.reconcile(run_id)
        metrics = {k: self._series(run_id, k) for k in ("loss", "grad_norm", "tokens_per_sec")}
        idle = None
        if run.status == RunStatus.RUNNING:
            idle = time.time() - (run.last_metric_at or run.started_at or run.created_at)
        anomalies = detect(
            metrics,
            running=run.status == RunStatus.RUNNING,
            seconds_since_last_metric=idle,
            config=self.detector,
        )
        bad = first_bad_step(anomalies)
        healthy_ckpt = self._last_healthy_checkpoint(run_id, bad) if anomalies else None
        return DetectionReport(
            run_id=run_id,
            status=run.status,
            healthy=not anomalies,
            first_bad_step=bad,
            anomalies=anomalies,
            last_healthy_checkpoint=healthy_ckpt,
        )

    # -- diagnosis -------------------------------------------------------------

    def diagnosis_input(self, run_id: str, caller: Principal = LOCAL) -> DiagnosisInput:
        """The same window the diagnostician was trained on, built from this run's live history."""
        self._owned(run_id, caller)
        run = self.reconcile(run_id)
        metrics = {k: self._series(run_id, k) for k in DIAGNOSIS_METRICS}
        lines: list[str] = []
        since = 0
        while len(lines) < MAX_DIAGNOSIS_LOG_LINES:
            page = self.logs(run_id, since=since, limit=1000, caller=caller)
            lines += page.lines
            if page.eof or not page.lines:
                break
            since = page.next_since
        idle = None
        if run.status == RunStatus.RUNNING:
            idle = time.time() - (run.last_metric_at or run.started_at or run.created_at)
        if run.backend == EXTERNAL_BACKEND:
            config = run.external.for_diagnosis() if run.external else {}
        else:
            config = run.config.model_dump()
        return build_input(
            run_id=run_id,
            status=run.status.value,
            exit_code=run.exit_code,
            config=config,
            metrics=metrics,
            logs=lines,
            seconds_since_last_metric=idle,
        )

    def diagnose(self, run_id: str, caller: Principal = LOCAL) -> DiagnosisResult:
        """Classify what went wrong and recommend one action. The model answers when one is
        configured; the rules answer when it fails, returns invalid JSON or cites evidence
        that is not in the run's own numbers."""
        inp = self.diagnosis_input(run_id, caller)
        start = time.perf_counter()
        fallback = None
        if self.diagnoser is not None:
            try:
                diagnosis = self.diagnoser.diagnose(inp)
            except DiagnoserError as exc:
                fallback = str(exc)
            else:
                if diagnosis.action != ACTION_FOR[diagnosis.failure_class]:
                    fallback = f"the model paired {diagnosis.failure_class} with the wrong action"
                elif grounded(diagnosis.evidence, render(inp)):
                    return DiagnosisResult(
                        run_id=run_id,
                        diagnosis=diagnosis,
                        diagnosed_by=self.diagnoser.name,
                        latency_ms=(time.perf_counter() - start) * 1000,
                    )
                else:
                    fallback = "the model cited evidence that is not in the run's history"
        return DiagnosisResult(
            run_id=run_id,
            diagnosis=self.rules.diagnose(inp),
            diagnosed_by=self.rules.name,
            fallback_reason=fallback,
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    def _last_healthy_checkpoint(self, run_id: str, bad_step: int | None) -> Checkpoint | None:
        candidates = [
            c
            for c in self.store.list_checkpoints(run_id)
            if isinstance(c.loss, float | int) and (bad_step is None or c.step < bad_step)
        ]
        return candidates[-1] if candidates else None

    # -- acting ----------------------------------------------------------------

    def cancel(self, run_id: str, caller: Principal = LOCAL) -> Run:
        self._owned(run_id, caller)
        run = self.reconcile(run_id)
        if run.status.terminal:
            raise ServiceError(f"run {run_id} already finished with status {run.status.value}")
        ref = self.store.backend_ref(run_id)
        message = "cancelled by request"
        if run.backend == EXTERNAL_BACKEND:
            message += "; a job using the gpuops reporter stops at its next report"
        self.store.set_status(run_id, RunStatus.CANCELLED, message=message)
        try:
            if ref is not None:
                try:
                    self.backend.cancel(ref)
                except BackendError as exc:
                    raise ServiceError(f"marked cancelled, but the backend could not stop the job: {exc}") from exc
        finally:
            self._settle(self.store.get_run(run_id))
        return self.store.get_run(run_id)

    def rollback(
        self,
        run_id: str,
        checkpoint_id: str | None = None,
        overrides: dict[str, Any] | None = None,
        cancel_parent: bool = True,
        *,
        caller: Principal = LOCAL,
        approved_usd: float | None = None,
    ) -> Run:
        """Start a child run from a healthy checkpoint of `run_id`, optionally with new hyperparameters.

        Rollback never changes the parent run. The child records its parent and the checkpoint it
        resumed from, so every recovery is traceable. The parent's injected fault is not inherited:
        a fault describes what went wrong in that run, it is not a setting.
        """
        self._owned(run_id, caller)
        parent = self.reconcile(run_id)
        if parent.backend == EXTERNAL_BACKEND:
            raise _not_ours(parent)
        if parent.finetune is not None:
            raise ServiceError("a diagnoser retrain keeps no checkpoints to roll back to; start a new retrain")
        overrides = overrides or {}
        fixed = set(overrides) - ROLLBACK_OVERRIDABLE
        if fixed:
            raise ServiceError(f"cannot change {sorted(fixed)} on rollback; allowed: {sorted(ROLLBACK_OVERRIDABLE)}")

        if checkpoint_id is not None:
            ckpt = self.store.get_checkpoint(checkpoint_id)
            if ckpt.run_id not in self.store.lineage(run_id):
                raise ServiceError(f"checkpoint {checkpoint_id} does not belong to run {run_id} or its ancestors")
        else:
            report = self.detect(run_id, caller)
            if report.healthy:
                raise ServiceError(
                    "the detector found nothing wrong with this run; pass checkpoint_id to roll back anyway"
                )
            if report.last_healthy_checkpoint is None:
                raise ServiceError(
                    f"no checkpoint was saved before the first anomaly (step {report.first_bad_step}); "
                    "relaunch from scratch instead"
                )
            ckpt = report.last_healthy_checkpoint

        try:
            config = TrainConfig.model_validate({**parent.config.model_dump(), **overrides})
        except ValidationError as exc:
            raise ServiceError(f"invalid overrides: {exc.errors(include_url=False)}") from exc
        if ckpt.step >= config.max_steps:
            raise ServiceError(f"checkpoint step {ckpt.step} is already at or past max_steps {config.max_steps}")

        est = self._check_spend(caller, config, parent.resource_class, approved_usd, resume_step=ckpt.step)
        if cancel_parent and not parent.status.terminal:
            self.cancel(run_id, caller)

        return self._create_and_start(
            caller,
            est,
            approved_usd,
            resume=ckpt,
            name=f"{parent.name}-rollback-{ckpt.step}",
            config=config,
            parent_run_id=parent.id,
            resume_checkpoint_id=ckpt.id,
        )

    def rollback_plan(
        self, run_id: str, checkpoint_id: str | None, overrides: dict[str, Any] | None, caller: Principal = LOCAL
    ) -> tuple[TrainConfig, str, int]:
        """What a rollback would run (config, resource class, resume step), for estimating before asking."""
        self._owned(run_id, caller)
        parent = self.store.get_run(run_id)
        if parent.backend == EXTERNAL_BACKEND:
            raise _not_ours(parent)
        if parent.finetune is not None:
            raise ServiceError("a diagnoser retrain keeps no checkpoints to roll back to; start a new retrain")
        config = TrainConfig.model_validate({**parent.config.model_dump(), **(overrides or {})})
        step = 0
        if checkpoint_id is not None:
            step = self.store.get_checkpoint(checkpoint_id).step
        else:
            report = self.detect(run_id, caller)
            if report.last_healthy_checkpoint is not None:
                step = report.last_healthy_checkpoint.step
        return config, parent.resource_class, step
