import json

import pytest

from gpuops.backends.base import JobState, JobStatus
from gpuops.models import FaultSpec, RunStatus, TrainConfig
from gpuops.service import ServiceError
from gpuops.tokens import verify_ingest_token

from .conftest import SECRET


def diverged_history(service, run_id: str, bad_step: int = 71, steps: int = 100) -> None:
    """Healthy loss until `bad_step`, then stuck high, with checkpoints every 20 steps."""
    rows = []
    for s in range(1, steps + 1):
        loss = 3.0 - s * 0.015 if s < bad_step else 6.0 + (s % 2) * 0.1
        rows.append((s, "loss", loss))
    service.store.add_metrics(run_id, rows)
    prefix = service.checkpoint_prefix(run_id)
    for s in range(20, steps + 1, 20):
        loss = 3.0 - s * 0.015 if s < bad_step else 6.0
        service.store.add_checkpoint(
            run_id, step=s, loss=loss, uri=f"{prefix}/ckpt-{s:07d}.pt", sha256="c" * 64, size_bytes=1
        )


def test_launch_builds_the_job_and_marks_running(app, fake_backend):
    run = app.service.launch("first", TrainConfig(max_steps=50), FaultSpec(kind="nan", at_step=10))
    assert run.status == RunStatus.RUNNING
    assert run.started_at is not None
    spec = fake_backend.submitted[0]
    assert spec.run_id == run.id
    argv = spec.argv
    assert argv[argv.index("--run-id") + 1] == run.id
    assert json.loads(argv[argv.index("--config") + 1])["max_steps"] == 50
    assert json.loads(argv[argv.index("--fault") + 1])["kind"] == "nan"
    assert argv[argv.index("--checkpoint-prefix") + 1].endswith(f"/runs/{run.id}")
    assert verify_ingest_token(SECRET, run.id, spec.env["GPUOPS_INGEST_TOKEN"])


def test_launch_rejects_bad_input(app):
    with pytest.raises(ServiceError, match="divisible"):
        app.service.launch("x", TrainConfig(n_embd=30, n_head=4))
    with pytest.raises(ServiceError, match="after max_steps"):
        app.service.launch("x", TrainConfig(max_steps=10), FaultSpec(kind="nan", at_step=11))


def test_status_follows_the_backend(app, fake_backend):
    run = app.service.launch("r")
    fake_backend.finish(run.id, 0)
    done = app.service.get(run.id)
    assert done.status == RunStatus.SUCCEEDED
    assert done.exit_code == 0


def test_preemption_is_explained(app, fake_backend):
    run = app.service.launch("r")
    fake_backend.finish(run.id, 143)
    got = app.service.get(run.id)
    assert got.status == RunStatus.FAILED
    assert "preempted" in got.message


def test_pending_backend_keeps_run_queued(app, fake_backend):
    run = app.service.launch("r")
    fake_backend.states[f"fake-{run.id}"] = JobStatus(JobState.PENDING)
    app.service.store.set_status(run.id, RunStatus.QUEUED, only_if_active=False)
    assert app.service.get(run.id).status == RunStatus.QUEUED


def test_cancel(app, fake_backend):
    run = app.service.launch("r")
    cancelled = app.service.cancel(run.id)
    assert cancelled.status == RunStatus.CANCELLED
    assert fake_backend.cancelled == [f"fake-{run.id}"]
    # The backend later reports the job died; cancelled stays cancelled.
    fake_backend.finish(run.id, 143)
    assert app.service.get(run.id).status == RunStatus.CANCELLED
    with pytest.raises(ServiceError, match="already finished"):
        app.service.cancel(run.id)


def test_detect_finds_divergence_and_the_last_healthy_checkpoint(app, fake_backend):
    run = app.service.launch("r", TrainConfig(max_steps=100))
    diverged_history(app.service, run.id)
    report = app.service.detect(run.id)
    assert not report.healthy
    assert report.first_bad_step == 71
    assert report.anomalies[0].kind == "loss_divergence"
    assert report.last_healthy_checkpoint.step == 60


def test_rollback_starts_a_child_from_the_last_healthy_checkpoint(app, fake_backend):
    parent = app.service.launch("r", TrainConfig(max_steps=100, lr=0.01))
    diverged_history(app.service, parent.id)
    child = app.service.rollback(parent.id, overrides={"lr": 0.001})

    assert child.parent_run_id == parent.id
    assert child.config.lr == 0.001
    assert child.config.max_steps == 100
    assert child.fault is None
    ckpt = app.service.store.get_checkpoint(child.resume_checkpoint_id)
    assert ckpt.step == 60
    argv = fake_backend.submitted[-1].argv
    assert argv[argv.index("--resume-from") + 1] == ckpt.uri
    # The still-running parent was stopped; its record is otherwise untouched.
    stopped = app.service.get(parent.id)
    assert stopped.status == RunStatus.CANCELLED
    assert stopped.config.lr == 0.01
    assert app.service.checkpoints(child.id).lineage == [parent.id, child.id]


def test_rollback_refuses_architecture_changes(app):
    run = app.service.launch("r")
    diverged_history(app.service, run.id)
    with pytest.raises(ServiceError, match="cannot change"):
        app.service.rollback(run.id, overrides={"n_layer": 8})


def test_rollback_refuses_a_healthy_run_unless_told_which_checkpoint(app):
    run = app.service.launch("r", TrainConfig(max_steps=100))
    app.service.store.add_metrics(run.id, [(s, "loss", 3.0 - s * 0.01) for s in range(1, 60)])
    ck = app.service.store.add_checkpoint(run.id, step=40, loss=2.6, uri="file:///x", sha256="d" * 64, size_bytes=1)
    with pytest.raises(ServiceError, match="found nothing wrong"):
        app.service.rollback(run.id)
    child = app.service.rollback(run.id, checkpoint_id=ck.id)
    assert child.resume_checkpoint_id == ck.id


def test_rollback_needs_a_checkpoint_before_the_fault(app):
    run = app.service.launch("r", TrainConfig(max_steps=100))
    diverged_history(app.service, run.id, bad_step=15)
    with pytest.raises(ServiceError, match="no checkpoint was saved before"):
        app.service.rollback(run.id)


def test_rollback_rejects_foreign_checkpoints(app):
    a = app.service.launch("a")
    b = app.service.launch("b")
    ck = app.service.store.add_checkpoint(b.id, step=10, loss=2.0, uri="file:///x", sha256="e" * 64, size_bytes=1)
    with pytest.raises(ServiceError, match="does not belong"):
        app.service.rollback(a.id, checkpoint_id=ck.id)


def test_query_metrics_validates_keys(app):
    run = app.service.launch("r")
    app.service.store.add_metrics(run.id, [(1, "loss", 3.0), (1, "lr", 0.1)])
    q = app.service.query_metrics(run.id, ["loss"])
    assert [s.key for s in q.series] == ["loss"]
    assert q.keys_available == ["loss", "lr"]
    with pytest.raises(ServiceError, match="unknown metric"):
        app.service.query_metrics(run.id, ["accuracy"])


def test_queue_lists_only_active_runs(app, fake_backend):
    a = app.service.launch("a")
    b = app.service.launch("b")
    fake_backend.finish(b.id)
    assert [e.run_id for e in app.service.queue().active] == [a.id]
