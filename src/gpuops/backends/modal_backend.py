"""Run jobs on Modal: rented GPUs (or CPU), billed by the second, with a hard timeout.

Deploy the job runner once from your own terminal (`modal deploy training/modal_app.py`),
then start gpuops with `GPUOPS_BACKEND=modal`. For each run:

- gpuops spawns `run_job` from the deployed app with the run's container shape (GPU type and
  count, CPU cores, memory) and a Modal timeout equal to the run's time cap. That timeout is
  the instance TTL: Modal stops the container there even if no gpuops replica is running.
- `run_job` (see `modal_runner`) stops the command itself a minute earlier so it can write its
  last log lines and checkpoint, tees the output into a Modal Dict that `logs()` pages
  through, and returns the exit code.
- Metrics reach gpuops through an ingest bridge: the job posts to 127.0.0.1 inside its
  container, the bridge puts each request on a Modal Queue with the run's own token still
  attached, and this backend's relay thread replays them to the local ingest API, which
  checks the token as usual. `GPUOPS_MODAL_INGEST=direct` skips the bridge for a gpuops that
  the internet can reach.
- Checkpoints go to the `gpuops-train` volume, mounted at /vol in every job container. Set
  `GPUOPS_ARTIFACT_ROOT=/vol/gpuops` so the checkpoint paths gpuops records are the paths the
  next container (a rollback) reads.
- `cancel()` cancels the call and terminates its container, which stops the billing.

The Modal SDK is imported only by `ModalSDK`, so the backend's logic is tested with a fake.
"""

from __future__ import annotations

import json
import logging
import math
import queue
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .base import BackendError, JobSpec, JobState, JobStatus, LogChunk
from .modal_runner import CHUNK_LINES, DEADLINE_EXIT, INGEST_PLACEHOLDER, chunk_key, meta_key

log = logging.getLogger("gpuops.modal")

APP_NAME = "gpuops-train"
FUNCTION_NAME = "run_job"
LOG_DICT = "gpuops-job-logs"
INGEST_QUEUE = "gpuops-ingest"
VOLUME_MOUNT = "/vol"
DEFAULT_ARTIFACT_ROOT = "/vol/gpuops"

MIN_TIMEOUT_S = 120
MAX_TIMEOUT_S = 24 * 3600  # Modal's own ceiling for a function timeout
DEADLINE_MARGIN_S = 60
"""The job is stopped inside the container this long before Modal's timeout."""

_RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class Poll:
    """Where a spawned call stands, in the backend's own words (no Modal types)."""

    done: bool
    value: Any = None
    error: str | None = None
    timed_out: bool = False


class ModalAPI(Protocol):
    """The handful of Modal calls the backend makes. `ModalSDK` is the real one."""

    def spawn(self, *, gpu: str | None, cpu: float, memory_mib: int, timeout_s: int, kwargs: dict[str, Any]) -> str: ...

    def poll(self, call_id: str) -> Poll: ...

    def cancel(self, call_id: str) -> None: ...

    def log_get(self, key: str) -> Any: ...

    def queue_take(self, n: int, timeout_s: float) -> list[dict[str, Any]]: ...


class ModalSDK:
    """`ModalAPI` over the real Modal client. Needs `pip install modal` and `modal setup`."""

    def __init__(self, app_name: str = APP_NAME, log_dict: str = LOG_DICT, queue: str = INGEST_QUEUE) -> None:
        import modal

        self.modal = modal
        self.app_name = app_name
        self._function: Any = None
        self._dict = modal.Dict.from_name(log_dict, create_if_missing=True)
        self._queue = modal.Queue.from_name(queue, create_if_missing=True)

    def _fn(self) -> Any:
        if self._function is None:
            try:
                fn = self.modal.Function.from_name(self.app_name, FUNCTION_NAME)
                fn.hydrate()
            except self.modal.exception.NotFoundError as exc:
                raise BackendError(
                    f"no {FUNCTION_NAME} in the Modal app {self.app_name}; deploy it first with "
                    "`modal deploy training/modal_app.py`"
                ) from exc
            self._function = fn
        return self._function

    def spawn(self, *, gpu: str | None, cpu: float, memory_mib: int, timeout_s: int, kwargs: dict[str, Any]) -> str:
        fn = self._fn().with_options(gpu=gpu, cpu=cpu, memory=memory_mib, timeout=timeout_s)
        return fn.spawn(**kwargs).object_id

    def poll(self, call_id: str) -> Poll:
        exc_mod = self.modal.exception
        call = self.modal.FunctionCall.from_id(call_id)
        try:
            return Poll(done=True, value=call.get(timeout=0))
        # Order matters: both of these subclass modal's TimeoutError, which means "not done yet".
        except exc_mod.FunctionTimeoutError:
            return Poll(done=True, error="Modal stopped the container at the run's timeout", timed_out=True)
        except exc_mod.OutputExpiredError:
            return Poll(done=True, error="Modal no longer holds this run's result (it expired)")
        except (TimeoutError, exc_mod.TimeoutError):
            return Poll(done=False)
        except Exception as exc:  # the call itself failed or was cancelled
            return Poll(done=True, error=f"{type(exc).__name__}: {exc}"[:500])

    def cancel(self, call_id: str) -> None:
        self.modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)

    def log_get(self, key: str) -> Any:
        return self._dict.get(key)

    def queue_take(self, n: int, timeout_s: float) -> list[dict[str, Any]]:
        try:
            return list(self._queue.get_many(n, block=True, timeout=timeout_s))
        except queue.Empty:
            return []


def memory_mib(value: str) -> int:
    """Kubernetes-style memory ("16Gi", "512Mi", "1G") to MiB, which is what Modal takes."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(Ki|Mi|Gi|Ti|K|M|G|T)?\s*", value or "")
    if not m:
        raise BackendError(f"cannot read memory size {value!r}; use something like 16Gi")
    n, unit = float(m.group(1)), m.group(2) or "Mi"
    factor = {"Ki": 1 / 1024, "Mi": 1, "Gi": 1024, "Ti": 1024**2, "K": 1e3 / 2**20, "M": 1e6 / 2**20}
    factor |= {"G": 1e9 / 2**20, "T": 1e12 / 2**20}
    return max(128, math.ceil(n * factor[unit]))


def timeouts(max_seconds: float | None, default_s: int) -> tuple[int, float]:
    """(Modal timeout, deadline inside the container) for a run's time cap."""
    timeout = math.ceil(max_seconds) if max_seconds else default_s
    timeout = min(max(timeout, MIN_TIMEOUT_S), MAX_TIMEOUT_S)
    return timeout, float(timeout - DEADLINE_MARGIN_S)


class IngestRelay:
    """Moves queued ingest requests from Modal to the local ingest API, token and all."""

    def __init__(
        self,
        take: Callable[[int, float], list[dict[str, Any]]],
        ingest_url: str,
        http: httpx.Client | None = None,
        batch: int = 100,
        wait_s: float = 5.0,
    ) -> None:
        self.take = take
        self.ingest_url = ingest_url.rstrip("/")
        self.http = http or httpx.Client(timeout=10.0)
        self.batch = batch
        self.wait_s = wait_s
        self.forwarded = 0
        self.dropped = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name="gpuops-modal-ingest", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            try:
                self.drain_once()
                backoff = 1.0
            except Exception:
                log.exception("ingest relay failed; retrying")
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 60.0)

    def drain_once(self) -> int:
        items = self.take(self.batch, self.wait_s)
        for item in items:
            self.forward(item)
        return len(items)

    def forward(self, item: dict[str, Any]) -> bool:
        run_id, kind = str(item.get("run_id", "")), str(item.get("kind", ""))
        if not _RUN_ID.match(run_id) or kind not in ("metrics", "checkpoints"):
            self.dropped += 1
            log.warning("dropped a malformed ingest item")
            return False
        url = f"{self.ingest_url}/v1/runs/{run_id}/{kind}"
        headers = {"Authorization": str(item.get("auth", "")), "Content-Type": "application/json"}
        for attempt in range(3):
            try:
                resp = self.http.post(url, content=str(item.get("body", "")), headers=headers)
            except httpx.HTTPError:
                time.sleep(0.5 * (attempt + 1))
                continue
            if resp.status_code < 500:
                if resp.status_code >= 400:
                    self.dropped += 1
                    log.warning("ingest refused a relayed %s for %s: %s", kind, run_id, resp.status_code)
                    return False
                self.forwarded += 1
                return True
            time.sleep(0.5 * (attempt + 1))
        self.dropped += 1
        log.warning("could not relay %s for %s to %s", kind, run_id, url)
        return False


class ModalBackend:
    name = "modal"
    can_finetune = True

    def __init__(
        self,
        ingest_url: str,
        *,
        api: ModalAPI | None = None,
        ingest: str = "queue",
        app_name: str = APP_NAME,
        default_timeout_s: int = 3600,
        relay_http: httpx.Client | None = None,
        start_relay: bool = True,
    ) -> None:
        if ingest not in ("queue", "direct"):
            raise ValueError(f"GPUOPS_MODAL_INGEST must be 'queue' or 'direct', not {ingest!r}")
        self.api: ModalAPI = api or ModalSDK(app_name)
        self.ingest = ingest
        self.default_timeout_s = default_timeout_s
        self.start_relay = start_relay
        self.relay = IngestRelay(self.api.queue_take, ingest_url, http=relay_http) if ingest == "queue" else None
        self._lock = threading.Lock()

    def _ensure_relay(self) -> None:
        if self.relay is not None and self.start_relay:
            with self._lock:
                self.relay.start()

    @staticmethod
    def _parse(ref: str) -> tuple[str, str]:
        try:
            data = json.loads(ref)
            return str(data["call"]), str(data["run"])
        except (ValueError, KeyError, TypeError) as exc:
            raise BackendError(f"not a Modal job reference: {ref!r}") from exc

    def submit(self, spec: JobSpec) -> str:
        if spec.gpus and not spec.accelerator:
            raise BackendError("this resource class asks for GPUs but names no Modal GPU type (accelerator)")
        argv = list(spec.argv)
        if self.ingest == "queue":
            # The job reports to the bridge inside its own container; the relay brings it home.
            argv = [INGEST_PLACEHOLDER if i > 0 and argv[i - 1] == "--ingest-url" else a for i, a in enumerate(argv)]
        timeout, deadline = timeouts(spec.max_seconds, self.default_timeout_s)
        kwargs = {
            "run_id": spec.run_id,
            "argv": argv,
            "env": dict(spec.env),
            "deadline_s": deadline,
            "ingest_queue": INGEST_QUEUE if self.ingest == "queue" else None,
            "log_dict": LOG_DICT,
        }
        try:
            call_id = self.api.spawn(
                gpu=spec.accelerator,
                cpu=float(spec.cpu or 1),
                memory_mib=memory_mib(spec.memory or "1Gi"),
                timeout_s=timeout,
                kwargs=kwargs,
            )
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f"Modal did not start the job: {exc}") from exc
        self._ensure_relay()
        return json.dumps({"call": call_id, "run": spec.run_id})

    def status(self, ref: str) -> JobStatus:
        call_id, run_id = self._parse(ref)
        self._ensure_relay()
        try:
            poll = self.api.poll(call_id)
        except Exception as exc:
            raise BackendError(f"could not ask Modal about {call_id}: {exc}") from exc
        if not poll.done:
            try:
                started = self.api.log_get(meta_key(run_id)) is not None
            except Exception:
                started = False
            if started:
                return JobStatus(JobState.RUNNING)
            return JobStatus(JobState.PENDING, message="waiting for a Modal container")
        if poll.error is not None:
            return JobStatus(JobState.FAILED, message=poll.error)
        value = poll.value if isinstance(poll.value, dict) else {}
        code = value.get("exit_code")
        if not isinstance(code, int):
            return JobStatus(JobState.FAILED, message="the Modal job returned no exit code")
        if code == 0:
            return JobStatus(JobState.SUCCEEDED, exit_code=0)
        message = value.get("message")
        if code == DEADLINE_EXIT and not message:
            message = "stopped at its time cap inside the Modal container"
        return JobStatus(JobState.FAILED, exit_code=code, message=message)

    def logs(self, ref: str, since: int = 0, limit: int = 200) -> LogChunk:
        _, run_id = self._parse(ref)
        try:
            meta = self.api.log_get(meta_key(run_id)) or {}
        except Exception as exc:
            raise BackendError(f"could not read the job's log from Modal: {exc}") from exc
        total = int(meta.get("lines", 0))
        since = max(0, since)
        end = min(total, since + max(1, limit))
        lines: list[str] = []
        if end > since:
            for k in range(since // CHUNK_LINES, (end - 1) // CHUNK_LINES + 1):
                chunk = self.api.log_get(chunk_key(run_id, k)) or []
                lo = max(since - k * CHUNK_LINES, 0)
                hi = min(end - k * CHUNK_LINES, len(chunk))
                lines += chunk[lo:hi]
        finished = bool(meta.get("done")) or self.status(ref).state in (JobState.SUCCEEDED, JobState.FAILED)
        return LogChunk(lines=lines, next_since=since + len(lines), finished=finished)

    def cancel(self, ref: str) -> None:
        call_id, _ = self._parse(ref)
        try:
            self.api.cancel(call_id)
        except Exception as exc:
            raise BackendError(f"Modal could not cancel {call_id}: {exc}") from exc
