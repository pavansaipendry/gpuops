"""The job's side of the ingest API."""

from __future__ import annotations

import json
import os
import sys
import time

import httpx


class IngestClient:
    def __init__(self, base_url: str, run_id: str, token: str, *, retries: int = 3) -> None:
        self.base = base_url.rstrip("/")
        self.run_id = run_id
        self.retries = retries
        headers = {"Authorization": f"Bearer {token}"}
        # The server hands the job the trace it was launched under; sending it back ties the job's
        # metrics and checkpoints to the tool call that started it.
        if traceparent := os.environ.get("TRACEPARENT"):
            headers["traceparent"] = traceparent
            if tracestate := os.environ.get("TRACESTATE"):
                headers["tracestate"] = tracestate
        self._http = httpx.Client(timeout=10.0, headers=headers)
        self._buffer: list[dict] = []

    def _post(self, path: str, payload: dict) -> None:
        # json.dumps keeps NaN/Infinity, which the ingest API accepts: a diverging loss is data.
        body = json.dumps(payload)
        url = f"{self.base}/v1/runs/{self.run_id}/{path}"
        for attempt in range(self.retries):
            try:
                resp = self._http.post(url, content=body, headers={"Content-Type": "application/json"})
                if resp.status_code < 500:
                    if resp.status_code >= 400:
                        print(f"gpuops ingest rejected {path}: {resp.status_code} {resp.text}", file=sys.stderr)
                    return
            except httpx.HTTPError as exc:
                if attempt == self.retries - 1:
                    print(f"gpuops ingest unreachable: {exc}", file=sys.stderr)
            time.sleep(0.5 * (attempt + 1))

    def metric(self, step: int, metrics: dict[str, float]) -> None:
        self._buffer.append({"step": step, "metrics": metrics})

    def flush(self) -> None:
        if self._buffer:
            batch, self._buffer = self._buffer, []
            self._post("metrics", {"points": batch})

    def checkpoint(self, step: int, loss: float | None, uri: str, sha256: str, size_bytes: int) -> None:
        self.flush()
        self._post("checkpoints", {"step": step, "loss": loss, "uri": uri, "sha256": sha256, "size_bytes": size_bytes})

    def close(self) -> None:
        self.flush()
        self._http.close()
