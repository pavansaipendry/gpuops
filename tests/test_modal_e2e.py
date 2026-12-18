"""The whole Modal path on this machine: launch over MCP, the container runner, the ingest bridge,
the queue, the relay and the real ingest API. Only Modal itself is played by threads here, and the
job's command is a small stdlib script instead of the PyTorch trainer, so it needs neither."""

from __future__ import annotations

import dataclasses
import json
import queue
import textwrap
import threading
import time
from typing import Any

import anyio
import pytest
from mcp import Client

from gpuops.backends.modal_backend import ModalBackend, Poll
from gpuops.backends.modal_runner import run_command
from gpuops.server import App, serve_ingest

pytestmark = pytest.mark.anyio

JOB = textwrap.dedent(
    """
    import os, sys, time
    from gpuops.job.client import IngestClient

    url, run_id = sys.argv[sys.argv.index("--ingest-url") + 1], sys.argv[-1]
    client = IngestClient(url, run_id, os.environ["GPUOPS_INGEST_TOKEN"])
    for step in range(1, 6):
        print(f"step {step} loss {2.0 / step:.3f}", flush=True)
        client.metric(step, {"loss": 2.0 / step, "grad_norm": 1.0})
    client.close()
    """
)


class LocalModal:
    """Plays Modal: `spawn` runs the container side in a thread, with an in-memory Dict and Queue."""

    def __init__(self) -> None:
        self.store: dict[str, Any] = {}
        self.queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self.calls: dict[str, dict[str, Any]] = {}
        self.spawned: list[dict[str, Any]] = []

    def spawn(self, *, gpu, cpu, memory_mib, timeout_s, kwargs) -> str:
        call_id = f"fc-{len(self.calls) + 1}"
        self.spawned.append({"gpu": gpu, "timeout_s": timeout_s, **kwargs})
        argv = ["{python}", "-c", JOB, "--ingest-url", "{ingest}", kwargs["run_id"]]
        call: dict[str, Any] = {}

        def container() -> None:
            call["result"] = run_command(
                kwargs["run_id"],
                argv,
                kwargs["env"],
                deadline_s=kwargs["deadline_s"],
                put_log=self.store.__setitem__,
                enqueue=self.queue.put,
                echo=False,
            )

        call["thread"] = threading.Thread(target=container, daemon=True)
        self.calls[call_id] = call
        call["thread"].start()
        return call_id

    def poll(self, call_id: str) -> Poll:
        call = self.calls[call_id]
        return Poll(done=True, value=call["result"]) if "result" in call else Poll(done=False)

    def cancel(self, call_id: str) -> None:
        pass

    def log_get(self, key: str) -> Any:
        return self.store.get(key)

    def queue_take(self, n: int, timeout_s: float) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        try:
            items.append(self.queue.get(timeout=min(timeout_s, 0.2)))
            while len(items) < n:
                items.append(self.queue.get_nowait())
        except queue.Empty:
            pass
        return items


async def test_a_modal_run_reports_home_through_the_queue(settings, db, tmp_path):
    book = tmp_path / "modal-prices.json"
    book.write_text(json.dumps([{"name": "free", "hourly_usd": 0, "effective_flops": 4e10, "backends": ["modal"]}]))
    settings = dataclasses.replace(settings, price_book=str(book))
    modal = LocalModal()
    backend = ModalBackend(settings.ingest_url, api=modal)
    app = App(settings, backend=backend, db=db)
    try:
        async with serve_ingest(app), Client(app.mcp) as c:
            launched = await c.call_tool(
                "launch_run", {"name": "on modal", "config": {"max_steps": 5}, "resource_class": "free"}
            )
            assert not launched.is_error, launched.content[0].text
            run_id = launched.structured_content["id"]
            # The job was told to report to the bridge in its container, not to our localhost.
            argv = modal.spawned[0]["argv"]
            assert argv[argv.index("--ingest-url") + 1] == "{ingest}"

            deadline = time.monotonic() + 30
            run: dict[str, Any] = {}
            while time.monotonic() < deadline:
                run = (await c.call_tool("get_run", {"run_id": run_id})).structured_content
                if run["status"] == "succeeded" and run.get("last_step") == 5:
                    break
                await anyio.sleep(0.2)
            assert run["status"] == "succeeded", run
            assert run["last_step"] == 5

            metrics = (await c.call_tool("query_metrics", {"run_id": run_id, "keys": ["loss"]})).structured_content
            assert [p["step"] for p in metrics["series"][0]["points"]] == [1, 2, 3, 4, 5]
            logs = (await c.read_resource(f"run://{run_id}/logs")).contents[0].text
            assert "step 5 loss 0.400" in logs
        assert backend.relay is not None and backend.relay.forwarded >= 1 and backend.relay.dropped == 0
    finally:
        if backend.relay is not None:
            backend.relay.stop()
