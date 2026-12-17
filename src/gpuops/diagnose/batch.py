"""Run Claude Message Batches under a hard dollar cap.

Used by the teacher and by the hosted-model evals. Nothing here runs unless
you call it with your own credentials (`ant auth login`, or ANTHROPIC_API_KEY
in your shell); the repo never stores a key.

How the cap holds: requests go out in chunks, one batch at a time. Before
each chunk, the runner works out the most that chunk could possibly cost (its
input tokens plus `max_tokens` of output for every request, at batch prices)
and only sends it if that worst case fits in what is left of the cap after the
real cost of every earlier batch. So total spend can never pass `max_usd`, and
in practice it lands well under, because most answers are far shorter than
`max_tokens`. State is saved after every step, so an interrupted run resumes
where it stopped instead of paying twice.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Standard API prices in $ per million tokens (input, output). Batches cost half.
# Check https://platform.claude.com/docs/en/about-claude/pricing before a big run.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
BATCH_DISCOUNT = 0.5
CACHE_WRITE = 1.25
CACHE_READ = 0.10
# Characters per token. The cap uses a deliberately low figure so its worst case errs high
# (numbers tokenize densely); the expected-cost estimate uses a typical one.
CHARS_PER_TOKEN_CAP = 2.0
CHARS_PER_TOKEN = 3.0


class CapReached(RuntimeError):
    pass


@dataclass(frozen=True)
class Item:
    custom_id: str
    params: dict[str, Any]


def price(model: str) -> tuple[float, float]:
    if model not in PRICES:
        raise ValueError(f"no price on file for {model}; add it to PRICES in gpuops.diagnose.batch")
    i, o = PRICES[model]
    return i * BATCH_DISCOUNT / 1e6, o * BATCH_DISCOUNT / 1e6


def estimate_input_tokens(params: dict[str, Any], chars_per_token: float = CHARS_PER_TOKEN) -> int:
    text = json.dumps(params.get("system", "")) + json.dumps(params.get("messages", []))
    if fmt := params.get("output_config", {}).get("format"):
        text += json.dumps(fmt)
    return math.ceil(len(text) / chars_per_token) + 50


def worst_case_usd(item: Item) -> float:
    """The most one request could cost: a high input estimate, all billed as a cache write,
    plus every allowed output token."""
    pin, pout = price(item.params["model"])
    tokens = estimate_input_tokens(item.params, CHARS_PER_TOKEN_CAP)
    return tokens * pin * CACHE_WRITE + item.params["max_tokens"] * pout


def usage_usd(model: str, usage: dict[str, Any]) -> float:
    pin, pout = price(model)
    return (
        (usage.get("input_tokens") or 0) * pin
        + (usage.get("cache_creation_input_tokens") or 0) * pin * CACHE_WRITE
        + (usage.get("cache_read_input_tokens") or 0) * pin * CACHE_READ
        + (usage.get("output_tokens") or 0) * pout
    )


@dataclass
class Plan:
    requests: int
    est_input_tokens: int
    worst_case_usd: float
    expected_usd: float
    fit_in_cap_expected: int


def plan(items: list[Item], max_usd: float, expected_output_tokens: int) -> Plan:
    worst = sum(worst_case_usd(i) for i in items)
    tokens = sum(estimate_input_tokens(i.params) for i in items)
    per: list[float] = []
    for i in items:
        pin, pout = price(i.params["model"])
        per.append(estimate_input_tokens(i.params) * pin + expected_output_tokens * pout)
    total, fit = 0.0, 0
    for c in per:
        if total + c > max_usd:
            break
        total += c
        fit += 1
    return Plan(len(items), tokens, round(worst, 2), round(sum(per), 2), fit)


class CappedBatchRunner:
    """Send items through the Message Batches API without ever passing `max_usd`."""

    def __init__(
        self,
        client: Any,
        state_path: Path,
        results_path: Path,
        *,
        max_usd: float,
        chunk_size: int = 250,
        poll_seconds: float = 30.0,
        log: Callable[[str], None] = print,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.state_path = state_path
        self.results_path = results_path
        self.max_usd = max_usd
        self.chunk_size = chunk_size
        self.poll_seconds = poll_seconds
        self.log = log
        self.sleep = sleep
        self.state: dict[str, Any] = (
            json.loads(state_path.read_text()) if state_path.exists() else {"spent_usd": 0.0, "batches": []}
        )

    # -- state --------------------------------------------------------------------

    def _save(self) -> None:
        tmp = self.state_path.with_name(self.state_path.name + ".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.replace(self.state_path)

    @property
    def spent(self) -> float:
        return float(self.state["spent_usd"])

    def sent_ids(self) -> set[str]:
        return {cid for b in self.state["batches"] for cid in b["ids"]}

    # -- running --------------------------------------------------------------------

    def run(self, items: Iterable[Item]) -> float:
        """Send everything not yet sent, chunk by chunk. Returns total spend so far."""
        for b in self.state["batches"]:
            if b["status"] != "collected":
                self._finish(b)
        sent = self.sent_ids()
        todo = [i for i in items if i.custom_id not in sent]
        while todo:
            remaining = self.max_usd - self.spent
            chunk: list[Item] = []
            worst = 0.0
            for item in todo[: self.chunk_size]:
                w = worst_case_usd(item)
                if worst + w > remaining:
                    break
                chunk.append(item)
                worst += w
            if not chunk:
                self.log(
                    f"stopping: ${self.spent:.2f} spent of the ${self.max_usd:.2f} cap, and the next request "
                    f"could cost up to ${worst_case_usd(todo[0]):.3f}. {len(todo)} requests not sent."
                )
                raise CapReached(f"{len(todo)} requests left unsent")
            batch = self.client.messages.batches.create(
                requests=[{"custom_id": i.custom_id, "params": i.params} for i in chunk]
            )
            entry = {
                "id": batch.id,
                "ids": [i.custom_id for i in chunk],
                "worst_usd": round(worst, 4),
                "status": "submitted",
                "actual_usd": None,
                "model": chunk[0].params["model"],
            }
            self.state["batches"].append(entry)
            self._save()
            self.log(f"sent batch {batch.id}: {len(chunk)} requests, worst case ${worst:.2f}")
            self._finish(entry)
            todo = todo[len(chunk) :]
        return self.spent

    def _finish(self, entry: dict[str, Any]) -> None:
        while True:
            b = self.client.messages.batches.retrieve(entry["id"])
            if b.processing_status == "ended":
                break
            self.log(f"batch {entry['id']}: {b.processing_status}, waiting")
            self.sleep(self.poll_seconds)
        cost = 0.0
        with self.results_path.open("a") as fh:
            for r in self.client.messages.batches.results(entry["id"]):
                row: dict[str, Any] = {"custom_id": r.custom_id, "type": r.result.type}
                if r.result.type == "succeeded":
                    msg = r.result.message
                    usage = msg.usage.model_dump() if hasattr(msg.usage, "model_dump") else dict(msg.usage)
                    cost += usage_usd(entry["model"], usage)
                    row["stop_reason"] = msg.stop_reason
                    row["text"] = next((b.text for b in msg.content if b.type == "text"), "")
                    row["usage"] = usage
                elif r.result.type == "errored":
                    row["error"] = str(r.result.error)
                fh.write(json.dumps(row) + "\n")
        entry["status"] = "collected"
        entry["actual_usd"] = round(cost, 4)
        self.state["spent_usd"] = round(self.spent + cost, 4)
        self._save()
        self.log(f"batch {entry['id']} done: ${cost:.2f}, ${self.spent:.2f} spent in total")
