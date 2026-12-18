"""The container side of the Modal backend. Runs inside `run_job` (training/modal_app.py).

It does three things around the job's command, all with the standard library so it can be
tested without Modal:

- **Logs.** Every output line goes to the container's stdout (so `modal app logs` shows it)
  and into a key-value store in fixed-size chunks, which is how gpuops pages through a
  job's log from outside. A `meta` key holds the line count.
- **Ingest bridge.** A Modal container usually cannot reach gpuops, which listens on
  localhost. The bridge listens on 127.0.0.1 inside the container and turns each ingest
  request into a queue item, with the request's Authorization header untouched. gpuops
  replays the item to its own ingest API, which checks the run's token as usual, so the
  bridge grants nothing the job did not already have.
- **Deadline.** The command is stopped (SIGTERM, then SIGKILL) at `deadline_s`, a little
  before Modal's own timeout, so the last log lines and checkpoint still get out.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

CHUNK_LINES = 200
DEADLINE_EXIT = 124
INGEST_PLACEHOLDER = "{ingest}"
INGEST_PATH = re.compile(r"^/v1/runs/([A-Za-z0-9_-]{1,64})/(metrics|checkpoints)$")
MAX_INGEST_BODY = 2_000_000


def meta_key(run_id: str) -> str:
    return f"{run_id}:meta"


def chunk_key(run_id: str, index: int) -> str:
    return f"{run_id}:{index}"


class LogWriter:
    """Collects lines and writes them to `put(key, value)` in chunks of CHUNK_LINES.

    Only chunks that changed since the last flush are written, then the meta key, so a
    reader that sees `lines: n` can always read the first n lines.
    """

    def __init__(self, run_id: str, put: Callable[[str, Any], None], echo: bool = True) -> None:
        self.run_id = run_id
        self.put = put
        self.echo = echo
        self.lines: list[str] = []
        self._flushed = 0
        self._lock = threading.Lock()

    def add(self, line: str) -> None:
        line = line.rstrip("\n")
        if self.echo:
            print(line, flush=True)
        with self._lock:
            self.lines.append(line[:4000])

    def flush(self, *, done: bool = False, exit_code: int | None = None) -> None:
        with self._lock:
            total = len(self.lines)
            start = self._flushed
            snapshot = self.lines[:total]
        first = start // CHUNK_LINES
        last = max(first, (total - 1) // CHUNK_LINES) if total else first
        if total > start:
            for k in range(first, last + 1):
                self.put(chunk_key(self.run_id, k), snapshot[k * CHUNK_LINES : (k + 1) * CHUNK_LINES])
        meta: dict[str, Any] = {"lines": total, "updated_at": time.time(), "done": done}
        if exit_code is not None:
            meta["exit_code"] = exit_code
        self.put(meta_key(self.run_id), meta)
        self._flushed = total


class IngestBridge:
    """An HTTP server on 127.0.0.1 that queues ingest requests for gpuops to replay."""

    def __init__(self, run_id: str, enqueue: Callable[[dict[str, Any]], None]) -> None:
        bridge = self
        self.run_id = run_id
        self.enqueue = enqueue
        self.accepted = 0

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # keep the job's log clean
                return

            def do_GET(self) -> None:
                self._reply(200 if self.path == "/healthz" else 404, {"ok": self.path == "/healthz"})

            def do_POST(self) -> None:
                match = INGEST_PATH.match(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                if not match or match.group(1) != bridge.run_id:
                    self._reply(404, {"error": "this bridge only forwards this run's ingest requests"})
                    return
                if length > MAX_INGEST_BODY:
                    self._reply(413, {"error": "body too large"})
                    return
                body = self.rfile.read(length).decode("utf-8", errors="replace")
                item = {
                    "run_id": match.group(1),
                    "kind": match.group(2),
                    "auth": self.headers.get("Authorization", ""),
                    "body": body,
                    "ts": time.time(),
                }
                try:
                    bridge.enqueue(item)
                except Exception as exc:  # the queue is down: let the job's client retry
                    self._reply(503, {"error": f"could not queue: {exc}"})
                    return
                bridge.accepted += 1
                self._reply(202, {"queued": True})

            def _reply(self, code: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> IngestBridge:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()


def _stop(proc: subprocess.Popen[str], grace_s: float) -> None:
    """SIGTERM the job's process group, then SIGKILL whatever is left after `grace_s`."""
    for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def run_command(
    run_id: str,
    argv: list[str],
    env: dict[str, str],
    *,
    deadline_s: float,
    put_log: Callable[[str, Any], None],
    enqueue: Callable[[dict[str, Any]], None] | None = None,
    cwd: str | Path | None = None,
    flush_every_s: float = 2.0,
    tick: Callable[[], None] | None = None,
    tick_every_s: float = 30.0,
    grace_s: float = 30.0,
    echo: bool = True,
) -> dict[str, Any]:
    """Run `argv` to completion or to the deadline. Returns {"exit_code", "message", "lines"}.

    `{python}` in argv is this interpreter; `{ingest}` is the bridge's URL (only with `enqueue`).
    `tick` runs every `tick_every_s` while the job runs (the Modal side commits the volume there,
    so checkpoints survive a container that is stopped from outside).
    """
    log = LogWriter(run_id, put_log, echo=echo)
    log.flush()  # the meta key tells gpuops the container has started
    started = time.monotonic()
    bridge = IngestBridge(run_id, enqueue) if enqueue is not None else None
    if bridge is not None:
        bridge.__enter__()
    try:
        cmd = [sys.executable if a == "{python}" else a for a in argv]
        if bridge is not None:
            cmd = [bridge.url if a == INGEST_PLACEHOLDER else a for a in cmd]
        elif INGEST_PLACEHOLDER in cmd:
            raise ValueError("argv asks for the ingest bridge but no queue was given")
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env={**os.environ, "PYTHONUNBUFFERED": "1", **env},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        reader = threading.Thread(target=lambda: [log.add(line) for line in proc.stdout or []], daemon=True)
        reader.start()
        message = None
        last_flush = last_tick = time.monotonic()
        while proc.poll() is None:
            now = time.monotonic()
            if now - started > deadline_s:
                log.add(f"gpuops: the run reached its time cap ({deadline_s:.0f} s in this container); stopping it")
                _stop(proc, grace_s)
                message = "stopped at its time cap inside the Modal container"
                break
            if now - last_flush >= flush_every_s:
                log.flush()
                last_flush = now
            if tick is not None and now - last_tick >= tick_every_s:
                _safe(tick, log)
                last_tick = now
            time.sleep(0.2)
        proc.wait()
        reader.join(timeout=10)
        code = DEADLINE_EXIT if message else proc.returncode
        if code < 0:  # killed by a signal: report it the way a shell would
            code = 128 - code
        if tick is not None:
            _safe(tick, log)
        log.flush(done=True, exit_code=code)
        return {"exit_code": code, "message": message, "lines": len(log.lines)}
    finally:
        if bridge is not None:
            bridge.__exit__()


def _safe(fn: Callable[[], None], log: LogWriter) -> None:
    try:
        fn()
    except Exception as exc:
        log.add(f"gpuops: background step failed: {exc}")
