"""The reporter: sends one training run's metrics, logs, checkpoints and state to gpuops.

It is written to sit inside someone else's training loop, so it holds to three rules:

- It never slows training down. Calls only append to a buffer; a background thread does the HTTP.
- It never breaks training. Network errors, a server that is down, a bad token: all of it is
  printed once to stderr and dropped. Nothing is raised into the caller.
- It stays small. Standard library only, so it installs anywhere a training job runs.

Only one process per run should report. By default a process reports only when it is rank 0
(the RANK or SLURM_PROCID environment variable is unset or 0).
"""

from __future__ import annotations

import atexit
import collections
import json
import math
import os
import signal
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections.abc import Mapping
from types import FrameType, TracebackType
from typing import Any, Literal

SIGTERM_EXIT = 143  # 128 + SIGTERM, what a preempted job exits with
INTERRUPT_EXIT = 130  # 128 + SIGINT
TRACEBACK_LINES = 30
MAX_LINE_CHARS = 2000
_ENV = ("GPUOPS_INGEST_URL", "GPUOPS_RUN_ID", "GPUOPS_INGEST_TOKEN")
_CONFIG_KEYS = ("lr", "batch_size", "max_steps", "grad_clip", "weight_decay", "checkpoint_every", "framework")

State = Literal["succeeded", "failed"]


def is_main_process() -> bool:
    """True unless a launcher says this process is a rank other than 0."""
    for var in ("RANK", "SLURM_PROCID"):
        value = os.environ.get(var)
        if value is not None:
            return value.strip() == "0"
    return True


def _warn(message: str) -> None:
    print(f"gpuops reporter: {message}", file=sys.stderr, flush=True)


def _number(value: Any) -> float | None:
    """A float from an int, float, numpy scalar or 0-d tensor; None for anything else (and for bools)."""
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class Reporter:
    """Reports one run. Use it as a context manager around training, or call `start` and `finish`.

        with Reporter() as gpuops:               # reads GPUOPS_INGEST_URL, GPUOPS_RUN_ID, GPUOPS_INGEST_TOKEN
            gpuops.start(config={"lr": 3e-4, "batch_size": 64, "max_steps": 10_000})
            for step in range(1, 10_001):
                loss, grad_norm = train_step()
                gpuops.metrics(step, {"loss": loss, "grad_norm": grad_norm, "lr": scheduler.get_last_lr()[0]})
                if gpuops.should_stop:           # someone cancelled the run in gpuops
                    break

    Leaving the block normally marks the run succeeded; an exception marks it failed and sends the
    traceback, then the exception carries on as usual.
    """

    def __init__(
        self,
        url: str | None = None,
        run_id: str | None = None,
        token: str | None = None,
        *,
        enabled: bool | None = None,
        flush_every: int = 20,
        flush_seconds: float = 5.0,
        max_queue: int = 1000,
        timeout: float = 10.0,
        retries: int = 3,
        catch_signals: bool = True,
    ) -> None:
        url = url or os.environ.get("GPUOPS_INGEST_URL")
        run_id = run_id or os.environ.get("GPUOPS_RUN_ID")
        token = token or os.environ.get("GPUOPS_INGEST_TOKEN")
        configured = bool(url and run_id and token)
        if enabled is None:
            enabled = configured and is_main_process()
        if enabled and not configured:
            missing = [name for name, value in zip(_ENV, (url, run_id, token), strict=True) if not value]
            _warn(f"not reporting: {', '.join(missing)} not set")
            enabled = False
        self.enabled = enabled
        self.run_id = run_id or ""
        self._base = (url or "").rstrip("/")
        self._token = token or ""
        self.flush_every = max(1, flush_every)
        self.flush_seconds = flush_seconds
        self.timeout = timeout
        self.retries = max(1, retries)
        self.catch_signals = catch_signals

        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._points: list[dict[str, Any]] = []
        self._lines: list[str] = []
        # Oldest items fall off when the server cannot keep up, so memory stays bounded.
        self._outbox: collections.deque[tuple[str, dict[str, Any]]] = collections.deque(maxlen=max(1, max_queue))
        self._dropped = 0
        self._inflight = False
        self._closing = False
        self._dead = False
        self._thread: threading.Thread | None = None
        self._finished = False
        self._remote_status: str | None = None
        self._last_step: int | None = None
        self._last_time: float | None = None
        self._last_tokens: float | None = None
        self._prev_excepthook: Any = None
        self._prev_sigterm: Any = None

    # -- lifecycle ---------------------------------------------------------------------

    def start(self, config: Mapping[str, Any] | None = None, *, framework: str | None = None) -> None:
        """Tell gpuops the run is training, with whatever hyperparameters you know. Safe to call twice."""
        if not self.enabled or self._finished:
            return
        payload: dict[str, Any] = {"state": "running"}
        clean = self._clean_config({**(config or {}), **({"framework": framework} if framework else {})})
        if clean:
            payload["config"] = clean
        with self._lock:
            self._enqueue("status", payload)
        self._ensure_running()

    def finish(self, state: State = "succeeded", *, exit_code: int | None = None, message: str | None = None) -> None:
        """Send what is buffered, record how the run ended and wait (up to the timeout) for it to go out."""
        if not self.enabled:
            return
        with self._lock:
            if self._finished:
                return
            self._finished = True
            self._flush_locked()
            payload: dict[str, Any] = {"state": state}
            if exit_code is not None:
                payload["exit_code"] = exit_code
            if message:
                payload["message"] = message[:500]
            self._enqueue("status", payload)
        self._spawn()
        self.close()

    def close(self, timeout: float | None = None) -> None:
        """Send everything buffered and stop the sender. Does not change the run's state."""
        if not self.enabled or self._thread is None:
            return
        with self._lock:
            self._flush_locked()
            self._closing = True
            self._wake.notify_all()
        self._thread.join(self.timeout * 2 if timeout is None else timeout)
        if self._dropped:
            _warn(f"dropped {self._dropped} reports the server could not take in time")
            self._dropped = 0

    def __enter__(self) -> Reporter:
        self.start()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if exc_type is None:
            self.finish("succeeded")
        else:
            self.fail(exc_type, exc, tb)

    # -- reporting ---------------------------------------------------------------------

    @property
    def should_stop(self) -> bool:
        """True once gpuops says the run was cancelled. Check it in the training loop and stop cleanly."""
        return self._remote_status == "cancelled"

    def metrics(self, step: int, values: Mapping[str, Any], *, tokens_seen: float | None = None) -> None:
        """Record metrics for an optimizer step. Values that are not numbers are skipped.

        Adds `step_time` (seconds per step since the previous call) unless you pass it, and
        `tokens_per_sec` when you pass `tokens_seen`, the total number of tokens trained on so far.
        For diagnosis, the useful keys are loss, grad_norm, lr, step_time and tokens_per_sec.
        """
        if not self.enabled or self._finished:
            return
        clean = {str(k): v for k, v in ((k, _number(v)) for k, v in values.items()) if v is not None}
        now = time.monotonic()
        step = int(step)
        with self._lock:
            prev_step, prev_time, prev_tokens = self._last_step, self._last_time, self._last_tokens
            if prev_step is not None and prev_time is not None and step > prev_step:
                elapsed = now - prev_time
                clean.setdefault("step_time", elapsed / (step - prev_step))
                if tokens_seen is not None and prev_tokens is not None and elapsed > 0 and tokens_seen >= prev_tokens:
                    clean.setdefault("tokens_per_sec", (tokens_seen - prev_tokens) / elapsed)
            if prev_step is None or step > prev_step:
                self._last_step, self._last_time = step, now
                if tokens_seen is not None:
                    self._last_tokens = float(tokens_seen)
            if not clean:
                return
            self._points.append({"step": step, "metrics": clean})
            if len(self._points) >= self.flush_every:
                self._flush_locked()
        self._ensure_running()

    def log(self, *lines: str) -> None:
        """Send log lines: warnings, errors, anything that would help explain the run. The diagnostician
        reads the last few, so keep per-step metric lines out of here."""
        if not self.enabled or self._finished:
            return
        clean = [part.rstrip()[:MAX_LINE_CHARS] for line in lines for part in str(line).splitlines()]
        clean = [line for line in clean if line]
        if not clean:
            return
        with self._lock:
            self._lines.extend(clean)
            if len(self._lines) >= 1000:
                self._flush_locked()
        self._ensure_running()

    def checkpoint(
        self,
        step: int,
        uri: str,
        *,
        loss: float | None = None,
        size_bytes: int | None = None,
        sha256: str | None = None,
    ) -> None:
        """Record that a checkpoint was saved, so detect_anomalies can name the last healthy one."""
        if not self.enabled or self._finished:
            return
        payload: dict[str, Any] = {"step": int(step), "uri": str(uri)}
        loss_value = _number(loss)
        if loss_value is not None and math.isfinite(loss_value):
            payload["loss"] = loss_value
        if size_bytes is not None:
            payload["size_bytes"] = int(size_bytes)
        if sha256:
            payload["sha256"] = sha256
        with self._lock:
            self._flush_locked()  # the checkpoint's metrics land before the checkpoint does
            self._enqueue("checkpoints", payload)
        self._ensure_running()

    def fail(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
        *,
        exit_code: int | None = None,
    ) -> None:
        """Send an exception's traceback and mark the run failed."""
        if not self.enabled or self._finished:
            return
        lines = traceback.format_exception(exc_type, exc, tb) if exc_type is not None else []
        self.log(*"".join(lines).splitlines()[-TRACEBACK_LINES:])
        name = exc_type.__name__ if exc_type is not None else "error"
        if exit_code is None:
            if exc_type is not None and issubclass(exc_type, KeyboardInterrupt):
                exit_code = INTERRUPT_EXIT
            else:
                exit_code = SIGTERM_EXIT if "SIGTERM" in name else 1
        self.finish("failed", exit_code=exit_code, message=f"{name}: {exc}" if exc else name)

    # -- internals ---------------------------------------------------------------------

    @staticmethod
    def _clean_config(config: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key in _CONFIG_KEYS:
            value = config.get(key)
            if value is None:
                continue
            if key == "framework":
                out[key] = str(value)[:40]
                continue
            number = _number(value)
            if number is None or not math.isfinite(number) or number < 0:
                continue
            if key in ("batch_size", "max_steps", "checkpoint_every"):
                if number >= 1:
                    out[key] = int(number)
            elif key in ("lr", "grad_clip"):
                if number > 0:
                    out[key] = number
            else:
                out[key] = number
        return out

    def _ensure_running(self) -> None:
        # Reports before `start` still go out: the first one turns the run to running on the server.
        if self._thread is None or not self._thread.is_alive():
            self._spawn()
            self._install_hooks()

    def _enqueue(self, kind: str, payload: dict[str, Any]) -> None:
        """Caller holds the lock."""
        if len(self._outbox) == self._outbox.maxlen:
            self._dropped += 1
        self._outbox.append((kind, payload))
        self._wake.notify_all()

    def _flush_locked(self) -> None:
        if self._points:
            self._enqueue("metrics", {"points": self._points})
            self._points = []
        while self._lines:
            batch, self._lines = self._lines[:1000], self._lines[1000:]
            self._enqueue("logs", {"lines": batch})

    def _spawn(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._closing = False
            self._thread = threading.Thread(target=self._run, name="gpuops-reporter", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while True:
            with self._lock:
                if not self._outbox and not self._closing:
                    self._wake.wait(self.flush_seconds)
                    if not self._outbox:
                        self._flush_locked()  # a quiet loop still sends what it has, so a hang is visible
                if not self._outbox:
                    if self._closing:
                        return
                    continue
                kind, payload = self._outbox.popleft()
            if not self._dead:
                self._send(kind, payload)

    def _send(self, kind: str, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        request = urllib.request.Request(
            f"{self._base}/v1/runs/{self.run_id}/{kind}",
            data=body,
            method="POST",
            headers={"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"},
        )
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    self._read_status(response.read())
                return
            except urllib.error.HTTPError as exc:
                detail = exc.read()[:300].decode(errors="replace")
                if exc.code in (401, 404, 409):
                    # Wrong token, unknown run or a run that cannot take this: nothing later will work either.
                    self._dead = True
                    _warn(f"stopped reporting: the server answered {exc.code} {detail}")
                    return
                if exc.code < 500:
                    _warn(f"the server rejected {kind}: {exc.code} {detail}")
                    return
                error: object = f"{exc.code} {detail}"
            except (urllib.error.URLError, OSError, ValueError) as exc:
                error = exc
            if attempt == self.retries - 1:
                _warn(f"could not send {kind} after {self.retries} tries: {error}")
                return
            time.sleep(0.5 * 2**attempt)

    def _read_status(self, raw: bytes) -> None:
        try:
            status = json.loads(raw).get("status")
        except (ValueError, AttributeError):
            return
        if isinstance(status, str):
            if status == "cancelled" and self._remote_status != "cancelled":
                _warn(f"run {self.run_id} was cancelled in gpuops; stopping at the next chance")
            self._remote_status = status

    def _install_hooks(self) -> None:
        """Catch the two ways a run dies without a clean exit: an uncaught exception and SIGTERM."""
        if self._prev_excepthook is not None:
            return
        self._prev_excepthook = sys.excepthook
        sys.excepthook = self._excepthook
        atexit.register(self.close)
        if self.catch_signals and threading.current_thread() is threading.main_thread():
            try:
                self._prev_sigterm = signal.signal(signal.SIGTERM, self._on_sigterm)
            except (ValueError, OSError):
                self._prev_sigterm = None

    def _excepthook(self, exc_type: type[BaseException], exc: BaseException, tb: TracebackType | None) -> None:
        try:
            self.fail(exc_type, exc, tb)
        finally:
            (self._prev_excepthook or sys.__excepthook__)(exc_type, exc, tb)

    def _on_sigterm(self, signum: int, frame: FrameType | None) -> None:
        previous = self._prev_sigterm
        step = f" at step {self._last_step}" if self._last_step is not None else ""
        self.log(f"received SIGTERM{step}")
        if callable(previous):
            # The program handles SIGTERM itself (Lightning does, for example); let it decide how to end.
            self._flush_now()
            previous(signum, frame)
            return
        if previous == signal.SIG_IGN:
            return
        self.finish("failed", exit_code=SIGTERM_EXIT, message="stopped by SIGTERM")
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)

    def _flush_now(self) -> None:
        with self._lock:
            self._flush_locked()
