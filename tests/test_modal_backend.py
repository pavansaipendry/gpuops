"""The gpuops side of the Modal backend, against a fake Modal API. Nothing here talks to Modal."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from gpuops.backends import make_backend
from gpuops.backends.base import BackendError, JobSpec, JobState
from gpuops.backends.modal_backend import (
    DEADLINE_MARGIN_S,
    INGEST_QUEUE,
    LOG_DICT,
    MAX_TIMEOUT_S,
    MIN_TIMEOUT_S,
    IngestRelay,
    ModalBackend,
    ModalSDK,
    Poll,
    memory_mib,
    timeouts,
)
from gpuops.backends.modal_runner import DEADLINE_EXIT, LogWriter, meta_key
from gpuops.config import Settings


@dataclass
class FakeModal:
    spawned: list[dict[str, Any]] = field(default_factory=list)
    polls: dict[str, Poll] = field(default_factory=dict)
    store: dict[str, Any] = field(default_factory=dict)
    cancelled: list[str] = field(default_factory=list)
    queue: list[dict[str, Any]] = field(default_factory=list)
    fail_spawn: Exception | None = None

    def spawn(self, *, gpu, cpu, memory_mib, timeout_s, kwargs) -> str:
        if self.fail_spawn:
            raise self.fail_spawn
        self.spawned.append({"gpu": gpu, "cpu": cpu, "memory_mib": memory_mib, "timeout_s": timeout_s, **kwargs})
        return f"fc-{len(self.spawned)}"

    def poll(self, call_id: str) -> Poll:
        return self.polls.get(call_id, Poll(done=False))

    def cancel(self, call_id: str) -> None:
        self.cancelled.append(call_id)

    def log_get(self, key: str) -> Any:
        return self.store.get(key)

    def queue_take(self, n: int, timeout_s: float) -> list[dict[str, Any]]:
        taken, self.queue = self.queue[:n], self.queue[n:]
        return taken


def spec(**kw: Any) -> JobSpec:
    base = {
        "run_id": "run-1",
        "argv": ["{python}", "job.py", "--ingest-url", "http://127.0.0.1:8765", "--x", "1"],
        "env": {"GPUOPS_INGEST_TOKEN": "tok"},
        "max_seconds": 600.0,
        "cpu": "4",
        "memory": "16Gi",
        "gpus": 1,
        "accelerator": "L4:1",
    }
    return JobSpec(**(base | kw))


@pytest.fixture
def api() -> FakeModal:
    return FakeModal()


@pytest.fixture
def backend(api: FakeModal) -> ModalBackend:
    return ModalBackend("http://127.0.0.1:8765", api=api, start_relay=False)


def test_submit_spawns_with_the_run_shape_and_cap(backend: ModalBackend, api: FakeModal):
    ref = backend.submit(spec())
    assert json.loads(ref) == {"call": "fc-1", "run": "run-1"}
    [call] = api.spawned
    assert (call["gpu"], call["cpu"], call["memory_mib"]) == ("L4:1", 4.0, 16384)
    # Modal's own timeout is the run's time cap; the job is stopped a minute before it.
    assert call["timeout_s"] == 600 and call["deadline_s"] == 600 - DEADLINE_MARGIN_S
    # The job reports to the bridge in its own container, not to an address Modal can't reach.
    assert call["argv"] == ["{python}", "job.py", "--ingest-url", "{ingest}", "--x", "1"]
    assert (call["ingest_queue"], call["log_dict"], call["env"]) == (
        INGEST_QUEUE,
        LOG_DICT,
        {"GPUOPS_INGEST_TOKEN": "tok"},
    )


def test_direct_ingest_leaves_the_url_alone(api: FakeModal):
    ModalBackend("https://gpuops.example.com", api=api, ingest="direct", start_relay=False).submit(spec())
    assert api.spawned[0]["argv"][3] == "http://127.0.0.1:8765"
    assert api.spawned[0]["ingest_queue"] is None


def test_a_gpu_class_must_name_its_modal_gpu(backend: ModalBackend):
    with pytest.raises(BackendError, match="accelerator"):
        backend.submit(spec(accelerator=None))


def test_a_cpu_job_asks_for_no_gpu(backend: ModalBackend, api: FakeModal):
    backend.submit(spec(gpus=0, accelerator=None, cpu=None, memory=None, max_seconds=None))
    assert api.spawned[0]["gpu"] is None
    assert api.spawned[0]["cpu"] == 1.0
    assert api.spawned[0]["timeout_s"] == backend.default_timeout_s


def test_spawn_failures_are_backend_errors(backend: ModalBackend, api: FakeModal):
    api.fail_spawn = RuntimeError("not signed in")
    with pytest.raises(BackendError, match="not signed in"):
        backend.submit(spec())


def test_status_follows_the_call(backend: ModalBackend, api: FakeModal):
    ref = backend.submit(spec())
    assert backend.status(ref).state is JobState.PENDING
    api.store[meta_key("run-1")] = {"lines": 0, "done": False}
    assert backend.status(ref).state is JobState.RUNNING
    api.polls["fc-1"] = Poll(done=True, value={"exit_code": 0, "message": None})
    assert backend.status(ref).state is JobState.SUCCEEDED
    api.polls["fc-1"] = Poll(done=True, value={"exit_code": 2, "message": None})
    assert (backend.status(ref).state, backend.status(ref).exit_code) == (JobState.FAILED, 2)
    api.polls["fc-1"] = Poll(done=True, value={"exit_code": DEADLINE_EXIT, "message": None})
    assert "time cap" in backend.status(ref).message
    api.polls["fc-1"] = Poll(done=True, error="Modal stopped the container at the run's timeout", timed_out=True)
    st = backend.status(ref)
    assert st.state is JobState.FAILED and "timeout" in st.message
    api.polls["fc-1"] = Poll(done=True, value=None)
    assert "no exit code" in backend.status(ref).message


def test_logs_page_across_chunks(backend: ModalBackend, api: FakeModal):
    ref = backend.submit(spec())
    writer = LogWriter("run-1", api.store.__setitem__, echo=False)
    for i in range(450):
        writer.add(f"line {i}")
    writer.flush()
    page = backend.logs(ref, since=150, limit=100)
    assert page.lines == [f"line {i}" for i in range(150, 250)]
    assert page.next_since == 250 and not page.finished
    tail = backend.logs(ref, since=440, limit=100)
    assert tail.lines[-1] == "line 449" and tail.next_since == 450
    writer.flush(done=True, exit_code=0)
    assert backend.logs(ref, since=450).finished


def test_logs_before_the_container_starts(backend: ModalBackend):
    page = backend.logs(backend.submit(spec()))
    assert page.lines == [] and page.next_since == 0


def test_cancel_stops_the_call(backend: ModalBackend, api: FakeModal):
    backend.cancel(backend.submit(spec()))
    assert api.cancelled == ["fc-1"]


def test_bad_refs_are_backend_errors(backend: ModalBackend):
    with pytest.raises(BackendError):
        backend.status("not json")


def test_memory_and_timeouts():
    assert memory_mib("16Gi") == 16384
    assert memory_mib("512Mi") == 512
    assert memory_mib("1G") == 954
    assert memory_mib("10Ki") == 128  # Modal's floor
    with pytest.raises(BackendError):
        memory_mib("lots")
    assert timeouts(10, 3600) == (MIN_TIMEOUT_S, MIN_TIMEOUT_S - DEADLINE_MARGIN_S)
    assert timeouts(1e9, 3600)[0] == MAX_TIMEOUT_S
    assert timeouts(None, 3600) == (3600, 3600 - DEADLINE_MARGIN_S)


# -- the relay that brings queued metrics home ------------------------------------------------


def relay_with(api: FakeModal, handler) -> IngestRelay:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return IngestRelay(api.queue_take, "http://127.0.0.1:8765/", http=http)


def item(**kw: Any) -> dict[str, Any]:
    return {"run_id": "run-1", "kind": "metrics", "auth": "Bearer tok", "body": '{"points": []}', "ts": 0} | kw


def test_relay_replays_with_the_jobs_own_token(api: FakeModal):
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(202)

    relay = relay_with(api, handler)
    api.queue = [item(), item(kind="checkpoints", body='{"step": 1}')]
    assert relay.drain_once() == 2
    assert [r.url.path for r in seen] == ["/v1/runs/run-1/metrics", "/v1/runs/run-1/checkpoints"]
    assert {r.headers["authorization"] for r in seen} == {"Bearer tok"}
    assert seen[1].content == b'{"step": 1}'
    assert relay.forwarded == 2


def test_relay_drops_what_it_should_not_forward(api: FakeModal):
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        return httpx.Response(401)

    relay = relay_with(api, handler)
    api.queue = [item(run_id="../admin"), item(kind="budgets"), item()]
    relay.drain_once()
    assert calls == ["/v1/runs/run-1/metrics"]  # the two malformed ones never left
    assert (relay.forwarded, relay.dropped) == (0, 3)


def test_relay_retries_server_errors(api: FakeModal, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("gpuops.backends.modal_backend.time.sleep", lambda _s: None)
    codes = iter([503, 500, 202])
    relay = relay_with(api, lambda _req: httpx.Response(next(codes)))
    assert relay.forward(item())


# -- the real SDK adapter, with Modal's exception types --------------------------------------


def test_sdk_poll_maps_modal_outcomes():
    modal = pytest.importorskip("modal")
    exc = modal.exception
    outcomes: dict[str, Any] = {
        "done": {"exit_code": 0},
        "running": exc.TimeoutError("not yet"),
        "timeout": exc.FunctionTimeoutError("timed out"),
        "expired": exc.OutputExpiredError("gone"),
        "crashed": RuntimeError("container died"),
    }

    def from_id(call_id: str):
        def get(timeout: float = 0):
            out = outcomes[call_id]
            if isinstance(out, BaseException):
                raise out
            return out

        return SimpleNamespace(get=get)

    sdk = object.__new__(ModalSDK)
    sdk.modal = SimpleNamespace(exception=exc, FunctionCall=SimpleNamespace(from_id=from_id))
    assert sdk.poll("done") == Poll(done=True, value={"exit_code": 0})
    assert sdk.poll("running") == Poll(done=False)
    assert sdk.poll("timeout").timed_out
    assert "expired" in sdk.poll("expired").error
    assert "container died" in sdk.poll("crashed").error


# -- choosing the backend ---------------------------------------------------------------------


def test_make_backend_needs_artifacts_on_the_volume(tmp_path):
    with pytest.raises(ValueError, match="/vol"):
        make_backend(Settings(backend="modal", artifact_root=str(tmp_path)))
