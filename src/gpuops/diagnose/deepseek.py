"""Run teacher requests against the DeepSeek API under a hard dollar cap.

An alternative to the Claude Batches path in `batch.py`, for when you have a
DeepSeek key instead. The key is read from DEEPSEEK_API_KEY in your own shell
and is never written anywhere by this code.

How the cap holds: before each request goes out, the runner reserves the most
that request could cost (a high estimate of its input tokens plus every allowed
output token, all at the peak-hour price) and only sends it if that fits in
what is left of the cap. When the answer comes back, the reservation is
replaced by its real cost from the usage DeepSeek reports, still priced at the
peak rate, so the recorded spend is never below the bill. A request whose
outcome is unknown (a timeout, a dropped connection, a 5xx) keeps its whole
reservation as spent. Every answer is appended to a jsonl file with its cost,
so a rerun picks up the spend so far and skips windows already answered.

Prices are from https://api-docs.deepseek.com/quick_start/pricing as of
December 2026. Check them before a big run.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .batch import CHARS_PER_TOKEN, CHARS_PER_TOKEN_CAP, CapReached, Item

BASE_URL = "https://api.deepseek.com"


@dataclass(frozen=True)
class Rates:
    """$ per million tokens: input on a cache hit, input on a cache miss, output."""

    hit: float
    miss: float
    out: float


# (off-peak, peak). Peak is 01:00 to 04:00 and 06:00 to 10:00 UTC on weekdays and costs double.
PRICES: dict[str, tuple[Rates, Rates]] = {
    "deepseek-flash": (Rates(0.003, 0.15, 0.6), Rates(0.006, 0.3, 1.2)),
    "deepseek-v4-pro": (Rates(0.022, 0.66, 1.98), Rates(0.044, 1.32, 3.96)),
}

FINISH_TO_STOP = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}


def rates(model: str, peak: bool = True) -> Rates:
    if model not in PRICES:
        raise ValueError(f"no price on file for {model}; add it to PRICES in gpuops.diagnose.deepseek")
    return PRICES[model][1 if peak else 0]


def estimate_input_tokens(params: dict[str, Any], chars_per_token: float = CHARS_PER_TOKEN) -> int:
    return math.ceil(len(json.dumps(params["messages"])) / chars_per_token) + 50


def worst_case_usd(item: Item) -> float:
    r = rates(item.params["model"])
    return (estimate_input_tokens(item.params, CHARS_PER_TOKEN_CAP) * r.miss + item.params["max_tokens"] * r.out) / 1e6


def usage_usd(model: str, usage: dict[str, Any], peak: bool = True) -> float:
    r = rates(model, peak)
    hit = usage.get("prompt_cache_hit_tokens") or 0
    miss = usage.get("prompt_cache_miss_tokens")
    if miss is None:  # older responses only give the total
        miss = (usage.get("prompt_tokens") or 0) - hit
    return (hit * r.hit + miss * r.miss + (usage.get("completion_tokens") or 0) * r.out) / 1e6


@dataclass
class DeepSeekPlan:
    requests: int
    est_input_tokens: int
    worst_case_usd: float
    expected_offpeak_usd: float
    expected_peak_usd: float
    fit_in_cap_expected: int


def plan(items: list[Item], max_usd: float, expected_output_tokens: int) -> DeepSeekPlan:
    tokens = sum(estimate_input_tokens(i.params) for i in items)

    def expected(item: Item, peak: bool) -> float:
        r = rates(item.params["model"], peak)
        return (estimate_input_tokens(item.params) * r.miss + expected_output_tokens * r.out) / 1e6

    total, fit = 0.0, 0
    for i in items:
        c = expected(i, peak=True)
        if total + c > max_usd:
            break
        total += c
        fit += 1
    return DeepSeekPlan(
        requests=len(items),
        est_input_tokens=tokens,
        worst_case_usd=round(sum(worst_case_usd(i) for i in items), 2),
        expected_offpeak_usd=round(sum(expected(i, peak=False) for i in items), 2),
        expected_peak_usd=round(sum(expected(i, peak=True) for i in items), 2),
        fit_in_cap_expected=fit,
    )


def client_from_env(timeout: float = 300.0) -> httpx.Client:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY is not set. Export it in your own shell, then run this again.")
    return httpx.Client(base_url=BASE_URL, headers={"Authorization": f"Bearer {key}"}, timeout=timeout)


class _Unknown(Exception):
    """The request may have been billed but no usage came back."""


class CappedDeepSeekRunner:
    """Send chat completions to DeepSeek, a few at a time, without ever passing `max_usd`."""

    def __init__(
        self,
        client: httpx.Client,
        results_path: Path,
        *,
        max_usd: float,
        workers: int = 8,
        retries: int = 3,
        log: Callable[[str], None] = print,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.results_path = results_path
        self.max_usd = max_usd
        self.workers = workers
        self.retries = retries
        self.log = log
        self.sleep = sleep
        self._lock = threading.Lock()
        self._spent = 0.0
        self._reserved = 0.0
        self._done: set[str] = set()
        if results_path.exists():
            for line in results_path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                self._spent += row.get("usd") or 0.0
                if row["type"] == "succeeded":
                    self._done.add(row["custom_id"])

    @property
    def spent(self) -> float:
        return round(self._spent, 6)

    def answered_ids(self) -> set[str]:
        return set(self._done)

    # -- one request -------------------------------------------------------------------

    def _post(self, item: Item) -> dict[str, Any]:
        """Returns a result row. Raises _Unknown when a request may have been billed without usage."""
        for attempt in range(self.retries + 1):
            try:
                resp = self.client.post("/chat/completions", json=item.params)
            except httpx.TransportError as exc:
                raise _Unknown(type(exc).__name__) from exc
            if resp.status_code == 429 and attempt < self.retries:
                self.sleep(2.0 * 2**attempt)
                continue
            if resp.status_code >= 500:
                raise _Unknown(f"HTTP {resp.status_code}")
            if resp.status_code != 200:
                # 4xx: rejected before any work, so nothing is billed.
                return {
                    "custom_id": item.custom_id,
                    "type": "errored",
                    "error": f"HTTP {resp.status_code}: {resp.text[:200]}",
                    "usd": 0.0,
                }
            body = resp.json()
            usage = body.get("usage") or {}
            choice = (body.get("choices") or [{}])[0]
            finish = choice.get("finish_reason")
            row: dict[str, Any] = {
                "custom_id": item.custom_id,
                "type": "succeeded" if finish in FINISH_TO_STOP else "errored",
                "stop_reason": FINISH_TO_STOP.get(finish, finish),
                "text": (choice.get("message") or {}).get("content") or "",
                "usage": usage,
                "usd": round(usage_usd(item.params["model"], usage), 6),
            }
            if row["type"] == "errored":
                row["error"] = f"finish_reason {finish}"
            return row
        return {"custom_id": item.custom_id, "type": "errored", "error": "rate limited", "usd": 0.0}

    def _one(self, item: Item, reserve: float) -> dict[str, Any]:
        try:
            row = self._post(item)
        except Exception as exc:  # noqa: BLE001 - any surprise may still have been billed
            row = {
                "custom_id": item.custom_id,
                "type": "errored",
                "error": f"{exc}; charged as worst case",
                "usd": round(reserve, 6),
            }
        with self._lock:
            self._reserved -= reserve
            self._spent += row["usd"]
            if row["type"] == "succeeded":
                self._done.add(item.custom_id)
            with self.results_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        return row

    # -- running -----------------------------------------------------------------------

    def run(self, items: Iterable[Item]) -> float:
        """Send everything not yet answered. Returns total spend so far."""
        todo = [i for i in items if i.custom_id not in self._done]
        self.log(f"{len(todo)} requests to send, ${self.spent:.2f} already spent of the ${self.max_usd:.2f} cap")
        pending: set[Future[dict[str, Any]]] = set()
        stopped_at: Item | None = None
        sent = 0
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for item in todo:
                w = worst_case_usd(item)
                while len(pending) >= self.workers:
                    _, pending = wait(pending, return_when=FIRST_COMPLETED)
                # If it does not fit, wait for in-flight answers: their real cost frees part of their reservation.
                while True:
                    with self._lock:
                        fits = self._spent + self._reserved + w <= self.max_usd
                        if fits:
                            self._reserved += w
                    if fits or not pending:
                        break
                    _, pending = wait(pending, return_when=FIRST_COMPLETED)
                if not fits:
                    stopped_at = item
                    break
                pending.add(pool.submit(self._one, item, w))
                sent += 1
                if sent % 100 == 0:
                    self.log(f"{sent} sent, ${self.spent:.2f} spent so far")
            wait(pending)
        if stopped_at is not None:
            left = len(todo) - sent
            self.log(
                f"stopping: ${self.spent:.2f} spent of the ${self.max_usd:.2f} cap, and the next request "
                f"could cost up to ${worst_case_usd(stopped_at):.4f}. {left} requests not sent."
            )
            raise CapReached(f"{left} requests left unsent")
        return self.spent
