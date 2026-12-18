"""Check a two-replica deploy end to end, through the load balancer.

    python deploy/compose/smoke.py [--url http://127.0.0.1:8000/mcp]

One MCP client, as an agent would use it. Every call goes through the balancer, which sends
consecutive requests to different replicas. The run is launched, watched, diagnosed and rolled
back with no regard for which replica answers, and a paid launch is approved: the approval is
asked by one replica and finished by whichever gets the retry. At the end it prints how many
calls each replica served and fails if either served none.

Uses the free cpu class and the gpu-sim class from deploy/compose/price-book.json, which is a
CPU job billed in the ledger only: nothing is charged to anyone.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from typing import Any

import anyio
import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp_types import ElicitResult

FAST = {"max_steps": 150, "checkpoint_every": 25, "flush_every": 5, "lr": 0.003}


class Smoke:
    def __init__(self, url: str) -> None:
        self.url = url
        self.served: Counter[str] = Counter()
        self.asked = 0

    async def _count(self, response: httpx2.Response) -> None:
        if upstream := response.headers.get("x-gpuops-upstream"):
            self.served[upstream.split(",")[-1].strip()] += 1

    async def on_elicit(self, ctx: Any, params: Any) -> ElicitResult:
        self.asked += 1
        return ElicitResult(action="accept", content={"approve": True})

    async def run(self) -> int:
        http = httpx2.AsyncClient(event_hooks={"response": [self._count]}, timeout=60)
        transport = streamable_http_client(self.url, http_client=http)
        async with Client(transport, elicitation_callback=self.on_elicit) as client:

            async def call(tool: str, **args: Any) -> dict[str, Any]:
                result = await client.call_tool(tool, args)
                if result.is_error:
                    raise SystemExit(f"{tool} failed: {result.content[0].text}")
                return result.structured_content

            async def wait(run_id: str, timeout: float = 180) -> dict[str, Any]:
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    run = await call("get_run", run_id=run_id)
                    if run["status"] in ("succeeded", "failed", "cancelled"):
                        return run
                    await anyio.sleep(1)
                raise SystemExit(f"run {run_id} did not finish in {timeout:.0f}s")

            step = lambda msg: print(f"  {msg}", flush=True)  # noqa: E731
            print(f"gpuops smoke test against {self.url}")
            parent = await call(
                "launch_run",
                name="smoke-spike",
                config=FAST,
                fault={"kind": "lr_spike", "at_step": 80, "factor": 50},
            )
            step(f"launched {parent['id']} (lr spike at step 80)")
            parent = await wait(parent["id"])
            step(f"{parent['id']} {parent['status']} at step {parent['last_step']}")
            diag = await call("diagnose_run", run_id=parent["id"])
            cls = diag["diagnosis"]["failure_class"]
            step(f"diagnosis: {cls}, onset step {diag['diagnosis']['onset_step']}")
            if cls != "lr_spike":
                raise SystemExit(f"expected lr_spike, got {cls}")
            child = await call("rollback_run", run_id=parent["id"], overrides={"lr": 0.001})
            step(f"rolled back to {child['id']} from checkpoint {child['resume_checkpoint_id']}")
            child = await wait(child["id"])
            step(f"{child['id']} {child['status']}, final loss {child['last_loss']:.3f}")
            if child["status"] != "succeeded":
                raise SystemExit("the rollback did not finish")

            paid = await call(
                "launch_run", name="smoke-paid", config={**FAST, "max_steps": 40}, resource_class="gpu-sim"
            )
            step(f"paid launch {paid['id']} after {self.asked} approval prompt(s), up to ${paid['max_usd']:.2f}")
            if self.asked != 1:
                raise SystemExit("expected exactly one approval prompt for the paid launch")
            await wait(paid["id"])
            budget = await call("get_budget")
            step(f"budget: ${budget['spent_usd']:.4f} spent, ${budget['held_usd']:.4f} held")

        print("calls served per replica:")
        for upstream, n in sorted(self.served.items()):
            print(f"  {upstream}: {n}")
        if len(self.served) < 2:
            print("FAIL: only one replica answered; is the balancer in front of both?")
            return 1
        print("OK")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000/mcp")
    args = parser.parse_args()
    return anyio.run(Smoke(args.url).run)


if __name__ == "__main__":
    sys.exit(main())
