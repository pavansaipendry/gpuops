"""The reporter that goes into someone else's training code, against a real ingest server over HTTP.

These need no PyTorch. The Hugging Face and Lightning callbacks are covered in test_reporter_frameworks.py.
"""

import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest
from gpuops_reporter import Reporter, is_main_process

from gpuops.models import RunStatus

FAST = {"flush_seconds": 0.05, "timeout": 2.0, "retries": 2, "catch_signals": False}


def wait_for(check, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while True:
        value = check()
        if value:
            return value
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting")
        time.sleep(0.02)


def series(app, run_id: str, key: str) -> list[tuple[int, float]]:
    points, _ = app.store.metric_series(run_id, key)
    return [(p.step, p.value) for p in points]


@pytest.fixture
def registered(app, ingest_server):
    reg = app.service.register_external("my-own-cluster-run")
    return reg


def reporter_for(reg, **kw) -> Reporter:
    return Reporter(reg.ingest_url, reg.run.id, reg.ingest_token, **{**FAST, **kw})


def test_a_plain_loop_reports_everything_and_succeeds(app, registered):
    run_id = registered.run.id
    with reporter_for(registered) as gpuops:
        gpuops.start(config={"lr": 3e-4, "batch_size": 64, "max_steps": 30, "momentum": 0.9}, framework="plain")
        for step in range(1, 31):
            gpuops.metrics(
                step, {"loss": 3.0 - step * 0.01, "grad_norm": 1.0, "note": "skipped"}, tokens_seen=step * 1000
            )
        gpuops.log("data loader warmed up")
        gpuops.checkpoint(30, "/scratch/me/ckpt-30", loss=2.7, size_bytes=123)

    run = app.service.get(run_id)
    assert run.status == RunStatus.SUCCEEDED
    assert run.exit_code is None or run.exit_code == 0
    assert run.external.lr == 3e-4 and run.external.batch_size == 64 and run.external.max_steps == 30
    assert run.external.framework == "plain"
    assert [s for s, _ in series(app, run_id, "loss")] == list(range(1, 31))
    assert set(app.store.metric_keys(run_id)) == {"loss", "grad_norm", "step_time", "tokens_per_sec"}
    assert [s for s, _ in series(app, run_id, "step_time")] == list(range(2, 31))
    assert app.service.logs(run_id).lines == ["data loader warmed up"]
    [ckpt] = app.service.checkpoints(run_id).checkpoints
    assert (ckpt.step, ckpt.uri, ckpt.size_bytes) == (30, "/scratch/me/ckpt-30", 123)


def test_an_exception_fails_the_run_with_its_traceback(app, registered):
    run_id = registered.run.id
    with pytest.raises(RuntimeError, match="CUDA error: an illegal memory access"), reporter_for(registered) as gpuops:
        gpuops.metrics(1, {"loss": 2.0})
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    run = app.service.get(run_id)
    assert run.status == RunStatus.FAILED
    assert run.exit_code == 1
    lines = app.service.logs(run_id).lines
    assert lines[0] == "Traceback (most recent call last):"
    assert lines[-1] == "RuntimeError: CUDA error: an illegal memory access was encountered"


def test_cancelling_in_gpuops_reaches_the_loop(app, registered):
    run_id = registered.run.id
    gpuops = reporter_for(registered, flush_every=1)
    gpuops.start()
    gpuops.metrics(1, {"loss": 2.0})
    wait_for(lambda: app.service.get(run_id).status == RunStatus.RUNNING)
    app.service.cancel(run_id)
    step = 1
    while not gpuops.should_stop:
        step += 1
        gpuops.metrics(step, {"loss": 2.0})
        assert step < 500, "the cancel never reached the reporter"
        time.sleep(0.01)
    gpuops.finish("succeeded")
    assert app.service.get(run_id).status == RunStatus.CANCELLED  # a cancel sticks


def test_nothing_is_sent_without_the_environment_or_off_rank_zero(monkeypatch, capsys):
    for var in ("GPUOPS_INGEST_URL", "GPUOPS_RUN_ID", "GPUOPS_INGEST_TOKEN", "RANK", "SLURM_PROCID"):
        monkeypatch.delenv(var, raising=False)
    assert not Reporter().enabled
    assert capsys.readouterr().err == ""  # quiet when not set up at all

    gpuops = Reporter(enabled=True, run_id="r1")
    assert not gpuops.enabled
    assert "GPUOPS_INGEST_URL, GPUOPS_INGEST_TOKEN not set" in capsys.readouterr().err

    monkeypatch.setenv("GPUOPS_INGEST_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("GPUOPS_RUN_ID", "r1")
    monkeypatch.setenv("GPUOPS_INGEST_TOKEN", "t")
    monkeypatch.setenv("RANK", "1")
    assert not is_main_process()
    assert not Reporter().enabled
    monkeypatch.setenv("RANK", "0")
    assert is_main_process()
    assert Reporter().enabled

    disabled = Reporter(enabled=False)
    with disabled:  # every call is a no-op
        disabled.metrics(1, {"loss": 1.0})
        disabled.log("x")
        disabled.checkpoint(1, "/x")
    assert disabled._thread is None


def test_a_wrong_token_stops_reporting_without_breaking_training(app, registered, capsys):
    gpuops = Reporter(registered.ingest_url, registered.run.id, "not-the-token", **FAST)
    with gpuops:
        for step in range(1, 50):
            gpuops.metrics(step, {"loss": 1.0})
    assert "stopped reporting: the server answered 401" in capsys.readouterr().err
    assert app.service.get(registered.run.id).status == RunStatus.QUEUED


def test_a_server_that_is_down_does_not_hang_or_raise(capsys):
    started = time.monotonic()
    gpuops = Reporter("http://127.0.0.1:9", "r1", "t", flush_seconds=0.05, timeout=0.5, retries=1, catch_signals=False)
    with gpuops:
        for step in range(1, 100):
            gpuops.metrics(step, {"loss": 1.0})
    assert time.monotonic() - started < 10
    assert "could not send" in capsys.readouterr().err


def test_a_full_outbox_drops_the_oldest_and_says_so(capsys):
    gpuops = Reporter("http://127.0.0.1:9", "r1", "t", max_queue=2, timeout=0.2, retries=1, catch_signals=False)
    with gpuops._lock:  # nothing is sent while we hold the lock
        for i in range(5):
            gpuops._enqueue("logs", {"lines": [str(i)]})
        assert [p["lines"] for _, p in gpuops._outbox] == [["3"], ["4"]]
        assert gpuops._dropped == 3


def job_env(reg) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("RANK", "SLURM_PROCID")}
    return {**env, **reg.env, "GPUOPS_INGEST_URL": reg.ingest_url}


def test_sigterm_marks_the_run_preempted(app, registered):
    """A preempted job gets SIGTERM; the reporter records it and the diagnosis says preemption."""
    job = textwrap.dedent(
        """
        import sys, time
        from gpuops_reporter import Reporter
        gpuops = Reporter(flush_seconds=0.05)
        gpuops.start(config={"lr": 3e-4})
        step = 0
        while True:
            step += 1
            gpuops.metrics(step, {"loss": 3.0 - step * 0.001, "grad_norm": 1.0, "lr": 3e-4})
            if step == 5:
                print("ready", flush=True)
            time.sleep(0.01)
        """
    )
    proc = subprocess.Popen([sys.executable, "-c", job], env=job_env(registered), stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "ready"
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(30) == -signal.SIGTERM  # it still dies by the signal, as the scheduler expects
    finally:
        proc.kill()

    run_id = registered.run.id
    run = app.service.get(run_id)
    assert run.status == RunStatus.FAILED
    assert run.exit_code == 143
    assert any(line.startswith("received SIGTERM at step ") for line in app.service.logs(run_id).lines)
    assert app.service.diagnose(run_id).diagnosis.failure_class == "preemption"


def test_an_uncaught_exception_outside_any_block_still_fails_the_run(app, registered):
    job = textwrap.dedent(
        """
        from gpuops_reporter import Reporter
        gpuops = Reporter(flush_seconds=0.05)
        gpuops.start()
        for step in range(1, 11):
            gpuops.metrics(step, {"loss": 2.0})
        raise ValueError("labels and logits have different shapes")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", job], env=job_env(registered), capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 1
    assert "ValueError: labels and logits" in proc.stderr  # the normal traceback still prints

    run = app.service.get(registered.run.id)
    assert run.status == RunStatus.FAILED
    assert app.service.logs(registered.run.id).lines[-1] == "ValueError: labels and logits have different shapes"
    assert [s for s, _ in series(app, registered.run.id, "loss")] == list(range(1, 11))
