"""The container side of the Modal backend, run for real on this machine (no Modal needed)."""

from __future__ import annotations

import json
import signal
import sys
import textwrap

import httpx
import pytest

from gpuops.backends.modal_runner import (
    CHUNK_LINES,
    DEADLINE_EXIT,
    IngestBridge,
    LogWriter,
    chunk_key,
    meta_key,
    run_command,
)

JOB = textwrap.dedent(
    """
    import sys
    from gpuops.job.client import IngestClient

    for i in range(450):
        print(f"line {i}")
    client = IngestClient(sys.argv[1], "run-1", "tok")
    client.metric(3, {"loss": 1.5})
    client.close()
    """
)


def run(argv: list[str], **kw):
    store: dict = {}
    queued: list[dict] = []
    kw.setdefault("deadline_s", 60)
    kw.setdefault("enqueue", queued.append)
    result = run_command("run-1", argv, {}, put_log=store.__setitem__, echo=False, **kw)
    return result, store, queued


def test_runs_the_job_and_keeps_its_log_in_chunks():
    result, store, queued = run(["{python}", "-c", JOB, "{ingest}"])
    assert result["exit_code"] == 0 and result["message"] is None
    meta = store[meta_key("run-1")]
    assert meta == {"lines": 450, "updated_at": meta["updated_at"], "done": True, "exit_code": 0}
    assert [len(store[chunk_key("run-1", k)]) for k in range(3)] == [CHUNK_LINES, CHUNK_LINES, 50]
    assert store[chunk_key("run-1", 2)][-1] == "line 449"
    # The metric went to the bridge in the container, which queued it with the job's own token.
    [item] = queued
    assert (item["run_id"], item["kind"], item["auth"]) == ("run-1", "metrics", "Bearer tok")
    assert json.loads(item["body"]) == {"points": [{"step": 3, "metrics": {"loss": 1.5}}]}


def test_stops_the_job_at_its_deadline():
    result, store, _ = run(["{python}", "-c", "import time; print('start', flush=True); time.sleep(60)"], deadline_s=1)
    assert result["exit_code"] == DEADLINE_EXIT
    assert "time cap" in result["message"]
    assert store[meta_key("run-1")]["exit_code"] == DEADLINE_EXIT
    assert any("time cap" in line for line in store[chunk_key("run-1", 0)])


def test_reports_exit_codes_like_a_shell():
    assert run(["{python}", "-c", "raise SystemExit(3)"])[0]["exit_code"] == 3
    killed = run(["{python}", "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"])[0]
    assert killed["exit_code"] == 128 + signal.SIGKILL


def test_commits_the_volume_while_running_and_at_the_end():
    ticks: list[int] = []
    run(["{python}", "-c", "import time; time.sleep(1.5)"], tick=lambda: ticks.append(1), tick_every_s=0.5)
    assert len(ticks) >= 2


def test_a_failing_tick_is_logged_not_fatal():
    def boom() -> None:
        raise RuntimeError("volume busy")

    result, store, _ = run(["{python}", "-c", "pass"], tick=boom)
    assert result["exit_code"] == 0
    assert any("volume busy" in line for line in store[chunk_key("run-1", 0)])


def test_ingest_placeholder_needs_a_queue():
    with pytest.raises(ValueError, match="no queue"):
        run_command("run-1", [sys.executable, "{ingest}"], {}, deadline_s=5, put_log=lambda *_: None, echo=False)


def test_bridge_forwards_only_its_own_run():
    queued: list[dict] = []
    with IngestBridge("run-1", queued.append) as bridge:
        ok = httpx.post(f"{bridge.url}/v1/runs/run-1/checkpoints", content="{}", headers={"Authorization": "Bearer t"})
        other = httpx.post(f"{bridge.url}/v1/runs/run-2/metrics", content="{}")
        odd = httpx.post(f"{bridge.url}/v1/runs/run-1/../admin", content="{}")
        health = httpx.get(f"{bridge.url}/healthz")
    assert ok.status_code == 202
    assert other.status_code == 404 and odd.status_code == 404
    assert health.status_code == 200
    assert [i["kind"] for i in queued] == ["checkpoints"]


def test_bridge_says_503_when_the_queue_is_down():
    def down(_item: dict) -> None:
        raise ConnectionError("queue unreachable")

    with IngestBridge("run-1", down) as bridge:
        resp = httpx.post(f"{bridge.url}/v1/runs/run-1/metrics", content="{}")
    assert resp.status_code == 503


def test_log_writer_rewrites_only_changed_chunks():
    writes: list[str] = []
    log = LogWriter("r", lambda key, _value: writes.append(key), echo=False)
    for i in range(CHUNK_LINES + 5):
        log.add(f"{i}\n")
    log.flush()
    assert writes == ["r:0", "r:1", "r:meta"]
    writes.clear()
    log.add("one more")
    log.flush()
    assert writes == ["r:1", "r:meta"]
