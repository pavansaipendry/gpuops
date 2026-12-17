"""Prices, cost estimates and the budget ledger.

Money is guarded three ways, and none of them trusts the agent:

1. Every launch reserves its worst-case cost (price times the run's time cap) against
   the caller's budget, inside a transaction, so two launches cannot spend the same
   dollars. Over budget means no launch, whatever anyone approved.
2. Above a threshold the user is asked first (see `server.py`), and each approval
   works once.
3. Every run has a time cap. A sweeper stops runs that reach it, so a hung job cannot
   keep billing.

When a run finishes, its reservation is released and the real cost (price times
wall-clock time, never more than the cap) is charged.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .db import Database
from .models import Budget, CostEstimate, ResourceClass, Run, TrainConfig

# Calibrated on a laptop CPU: the default tiny model (about 108k parameters, 1,024 tokens a
# step) trains at about 14 ms a step on one thread, which is about 4.7e10 FLOP/s.
CPU = ResourceClass(
    name="cpu",
    hourly_usd=0.0,
    effective_flops=4e10,
    backends=["local", "kubernetes"],
    cpu="1",
    memory="1Gi",
    description="One CPU core. Free.",
)

# An example rented GPU. The price is a placeholder: put your provider's real quote in a
# price book before you trust any estimate from it.
GPU_SMALL = ResourceClass(
    name="gpu-small",
    hourly_usd=0.30,
    effective_flops=1e13,
    backends=["kubernetes"],
    cpu="4",
    memory="16Gi",
    gpus=1,
    description="One consumer GPU, priced as an example. Set a real price in the price book.",
)

STARTUP_SECONDS = 30.0
"""Fixed overhead per run: scheduling, image start, data load."""

CAP_FACTOR = 2.0
CAP_SLACK_SECONDS = 300.0
"""Time cap = estimate times CAP_FACTOR plus CAP_SLACK_SECONDS."""


class BudgetError(ValueError):
    """The launch would go over the caller's budget."""


def load_price_book(path: str | None) -> dict[str, ResourceClass]:
    """`{name: ResourceClass}` from a JSON list, or the built-in book when `path` is None."""
    if path is None:
        return {c.name: c for c in (CPU, GPU_SMALL)}
    entries = json.loads(Path(path).read_text())
    classes = [ResourceClass.model_validate(e) for e in entries]
    return {c.name: c for c in classes}


def model_params(config: TrainConfig, vocab: int = 64) -> int:
    """Approximate parameter count of the job's GPT: embeddings plus 12*d^2 per layer."""
    d = config.n_embd
    return vocab * d + config.block_size * d + config.n_layer * 12 * d * d + d * vocab


def estimate(
    config: TrainConfig, rc: ResourceClass, *, resume_step: int = 0, approval_usd: float = 0.0
) -> CostEstimate:
    """Run time from 6 * params * tokens per step, divided by the class's sustained FLOP/s."""
    params = model_params(config)
    steps = max(0, config.max_steps - resume_step)
    flops = 6.0 * params * config.batch_size * config.block_size * steps
    seconds = STARTUP_SECONDS + flops / rc.effective_flops
    cap = seconds * CAP_FACTOR + CAP_SLACK_SECONDS
    per_second = rc.hourly_usd / 3600.0
    max_usd = round(cap * per_second, 4)
    return CostEstimate(
        resource_class=rc.name,
        hourly_usd=rc.hourly_usd,
        params=params,
        estimated_seconds=round(seconds, 1),
        estimated_usd=round(seconds * per_second, 4),
        max_seconds=round(cap, 1),
        max_usd=max_usd,
        needs_approval=rc.paid and max_usd > approval_usd,
    )


def actual_cost(run: Run, rc_hourly: float, now: float | None = None) -> float:
    """Wall-clock time from start to finish (or now), at the class price, never above the cap."""
    if run.started_at is None:
        return 0.0
    end = run.finished_at or now or time.time()
    return round(min(max(0.0, end - run.started_at) * rc_hourly / 3600.0, run.max_usd), 4)


class Ledger:
    """Per-caller budgets. Rows are (run, kind): one `hold`, then one `charge` and one `release`.

    The primary key on (run_id, kind) makes settling idempotent: every replica's sweeper can
    try to settle the same run and only the first write lands.
    """

    def __init__(self, db: Database, default_limit_usd: float) -> None:
        self.db = db
        self.default_limit_usd = default_limit_usd

    def _ensure(self, subject: str) -> None:
        self.db.execute(
            "INSERT INTO budgets (subject, limit_usd, updated_at) VALUES (?, ?, ?) ON CONFLICT (subject) DO NOTHING",
            (subject, self.default_limit_usd, time.time()),
        )

    def _lock(self, subject: str) -> float:
        suffix = " FOR UPDATE" if self.db.dialect == "postgres" else ""
        row = self.db.fetchone(f"SELECT limit_usd FROM budgets WHERE subject = ?{suffix}", (subject,))
        assert row is not None
        return float(row["limit_usd"])

    def _totals(self, subject: str) -> tuple[float, float]:
        rows = self.db.fetchall(
            "SELECT kind, COALESCE(SUM(amount_usd), 0) AS total FROM ledger WHERE subject = ? GROUP BY kind",
            (subject,),
        )
        sums = {r["kind"]: float(r["total"]) for r in rows}
        return sums.get("charge", 0.0), sums.get("hold", 0.0) - sums.get("release", 0.0)

    def budget(self, subject: str) -> Budget:
        self._ensure(subject)
        limit = self._lock(subject)
        spent, held = self._totals(subject)
        return Budget(
            subject=subject,
            limit_usd=limit,
            spent_usd=round(spent, 4),
            held_usd=round(held, 4),
            remaining_usd=round(limit - spent - held, 4),
        )

    def set_limit(self, subject: str, limit_usd: float) -> Budget:
        self._ensure(subject)
        self.db.execute(
            "UPDATE budgets SET limit_usd = ?, updated_at = ? WHERE subject = ?", (limit_usd, time.time(), subject)
        )
        return self.budget(subject)

    def hold(self, subject: str, run_id: str, amount_usd: float) -> None:
        """Reserve `amount_usd`, or raise BudgetError. Call inside the transaction that creates the run."""
        if amount_usd <= 0:
            return
        self._ensure(subject)
        limit = self._lock(subject)
        spent, held = self._totals(subject)
        remaining = limit - spent - held
        if amount_usd > remaining + 1e-9:
            raise BudgetError(
                f"this run can cost up to ${amount_usd:.2f} but only ${max(0.0, remaining):.2f} "
                f"of the ${limit:.2f} budget is left"
            )
        self._insert(run_id, "hold", subject, amount_usd)

    def settle(self, run: Run, hourly_usd: float) -> bool:
        """Charge the real cost and release the hold for a finished run. True if this call settled it."""
        row = self.db.fetchone("SELECT amount_usd FROM ledger WHERE run_id = ? AND kind = 'hold'", (run.id,))
        if row is None:
            return False
        with self.db.transaction():
            settled = self._insert(run.id, "release", run.owner, float(row["amount_usd"]))
            if settled:
                self._insert(run.id, "charge", run.owner, actual_cost(run, hourly_usd))
        return settled

    def unsettled(self, limit: int = 1000) -> list[str]:
        """Runs that hold budget and have not been settled yet."""
        rows = self.db.fetchall(
            "SELECT h.run_id FROM ledger h LEFT JOIN ledger r ON r.run_id = h.run_id AND r.kind = 'release'"
            " WHERE h.kind = 'hold' AND r.run_id IS NULL LIMIT ?",
            (limit,),
        )
        return [r["run_id"] for r in rows]

    def _insert(self, run_id: str, kind: str, subject: str, amount: float) -> bool:
        return (
            self.db.execute(
                "INSERT INTO ledger (run_id, kind, subject, amount_usd, created_at) VALUES (?, ?, ?, ?, ?)"
                " ON CONFLICT (run_id, kind) DO NOTHING",
                (run_id, kind, subject, amount, time.time()),
            )
            == 1
        )
