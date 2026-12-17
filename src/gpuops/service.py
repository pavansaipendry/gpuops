"""Run orchestration: the logic behind every MCP tool.

The service ties the store, a compute backend and the detector together. It is
plain synchronous Python with no MCP types in it, so it is easy to test and the
MCP layer stays a thin adapter.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import ValidationError

from .backends import Backend, BackendError, JobSpec, JobState
from .config import Settings
from .detect import DetectorConfig, detect, first_bad_step
from .models import (
    Checkpoint,
    CheckpointList,
    DetectionReport,
    FaultSpec,
    LogPage,
    MetricSeries,
    MetricsQuery,
    QueueEntry,
    QueueView,
    Run,
    RunStatus,
    TrainConfig,
    decode_value,
)
from .store import RunStore
from .tokens import ingest_token

# Hyperparameters a rollback may change. Architecture fields are fixed by the checkpoint.
ROLLBACK_OVERRIDABLE = {"lr", "batch_size", "grad_clip", "weight_decay", "max_steps", "checkpoint_every", "seed"}

PREEMPTED_EXIT = 143  # 128 + SIGTERM


class ServiceError(ValueError):
    """A request the caller can fix; the message is shown to the model as-is."""


class RunService:
    def __init__(self, settings: Settings, store: RunStore, backend: Backend) -> None:
        self.settings = settings
        self.store = store
        self.backend = backend
        self.detector = DetectorConfig(stall_seconds=settings.stall_seconds)

    # -- launching -----------------------------------------------------------

    def checkpoint_prefix(self, run_id: str) -> str:
        return self.settings.artifact_uri("runs", run_id)

    def _job_spec(self, run: Run, resume: Checkpoint | None) -> JobSpec:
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
        env = {"GPUOPS_INGEST_TOKEN": ingest_token(self.settings.ingest_secret, run.id)}
        return JobSpec(run_id=run.id, argv=argv, env=env)

    def _start(self, run: Run, resume: Checkpoint | None = None) -> Run:
        try:
            ref = self.backend.submit(self._job_spec(run, resume))
        except BackendError as exc:
            self.store.set_status(run.id, RunStatus.FAILED, message=str(exc))
            raise ServiceError(f"the {self.backend.name} backend could not start the run: {exc}") from exc
        self.store.mark_started(run.id, ref)
        return self.reconcile(run.id)

    def launch(self, name: str, config: TrainConfig | None = None, fault: FaultSpec | None = None) -> Run:
        config = config or TrainConfig()
        if config.n_embd % config.n_head:
            raise ServiceError("n_embd must be divisible by n_head")
        if fault is not None and fault.at_step > config.max_steps:
            raise ServiceError(f"fault.at_step ({fault.at_step}) is after max_steps ({config.max_steps})")
        run = self.store.create_run(name=name, backend=self.backend.name, config=config, fault=fault)
        return self._start(run)

    # -- reading -------------------------------------------------------------

    def reconcile(self, run_id: str) -> Run:
        """Refresh a run's status from the backend. Safe to call from any replica, any time."""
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

    def get(self, run_id: str) -> Run:
        return self.reconcile(run_id)

    def list_runs(self, status: list[RunStatus] | None = None, limit: int = 50) -> list[Run]:
        runs = self.store.list_runs(status=status, limit=limit)
        return [self.reconcile(r.id) if not r.status.terminal else r for r in runs]

    def logs(self, run_id: str, since: int = 0, limit: int = 200) -> LogPage:
        self.store.get_run(run_id)
        ref = self.store.backend_ref(run_id)
        if ref is None:
            return LogPage(run_id=run_id, lines=[], next_since=since, eof=False)
        limit = max(1, min(limit, 1000))
        chunk = self.backend.logs(ref, since=max(0, since), limit=limit)
        return LogPage(
            run_id=run_id,
            lines=chunk.lines,
            next_since=chunk.next_since,
            eof=chunk.finished and len(chunk.lines) < limit,
        )

    def query_metrics(
        self, run_id: str, keys: list[str] | None = None, since: int = 0, limit: int = 500
    ) -> MetricsQuery:
        self.store.get_run(run_id)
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

    def checkpoints(self, run_id: str) -> CheckpointList:
        self.store.get_run(run_id)
        return CheckpointList(
            run_id=run_id, checkpoints=self.store.list_checkpoints(run_id), lineage=self.store.lineage(run_id)
        )

    def queue(self) -> QueueView:
        active = self.list_runs(status=[RunStatus.QUEUED, RunStatus.RUNNING], limit=200)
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

    def detect(self, run_id: str) -> DetectionReport:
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

    def _last_healthy_checkpoint(self, run_id: str, bad_step: int | None) -> Checkpoint | None:
        candidates = [
            c
            for c in self.store.list_checkpoints(run_id)
            if isinstance(c.loss, float | int) and (bad_step is None or c.step < bad_step)
        ]
        return candidates[-1] if candidates else None

    # -- acting ----------------------------------------------------------------

    def cancel(self, run_id: str) -> Run:
        run = self.reconcile(run_id)
        if run.status.terminal:
            raise ServiceError(f"run {run_id} already finished with status {run.status.value}")
        ref = self.store.backend_ref(run_id)
        self.store.set_status(run_id, RunStatus.CANCELLED, message="cancelled by request")
        if ref is not None:
            try:
                self.backend.cancel(ref)
            except BackendError as exc:
                raise ServiceError(f"marked cancelled, but the backend could not stop the job: {exc}") from exc
        return self.store.get_run(run_id)

    def rollback(
        self,
        run_id: str,
        checkpoint_id: str | None = None,
        overrides: dict[str, Any] | None = None,
        cancel_parent: bool = True,
    ) -> Run:
        """Start a child run from a healthy checkpoint of `run_id`, optionally with new hyperparameters.

        Rollback never changes the parent run. The child records its parent and the checkpoint it
        resumed from, so every recovery is traceable. The parent's injected fault is not inherited:
        a fault describes what went wrong in that run, it is not a setting.
        """
        parent = self.reconcile(run_id)
        overrides = overrides or {}
        fixed = set(overrides) - ROLLBACK_OVERRIDABLE
        if fixed:
            raise ServiceError(f"cannot change {sorted(fixed)} on rollback; allowed: {sorted(ROLLBACK_OVERRIDABLE)}")

        if checkpoint_id is not None:
            ckpt = self.store.get_checkpoint(checkpoint_id)
            if ckpt.run_id not in self.store.lineage(run_id):
                raise ServiceError(f"checkpoint {checkpoint_id} does not belong to run {run_id} or its ancestors")
        else:
            report = self.detect(run_id)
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

        if cancel_parent and not parent.status.terminal:
            self.cancel(run_id)

        child = self.store.create_run(
            name=f"{parent.name}-rollback-{ckpt.step}",
            backend=self.backend.name,
            config=config,
            parent_run_id=parent.id,
            resume_checkpoint_id=ckpt.id,
        )
        return self._start(child, resume=ckpt)
