"""A deterministic diagnoser.

It answers when no model is configured or the model fails, and it is the
baseline every model is scored against. It reads only the DiagnosisInput, the
same text the model sees, so the comparison is fair.
"""

from __future__ import annotations

import re
import statistics

from .schema import Diagnosis, DiagnosisInput, FailureClass, MetricRow
from .targets import parse_cell, template

STEP_IN_TEXT = re.compile(r"(?:at step|\(step) (\d+)")
STALL_FACTOR = 20.0
LR_FACTOR = 1.5


def _first_step(row: MetricRow) -> int:
    return int(row.steps.split("-")[0])


def _step_from_log(inp: DiagnosisInput, needle: str) -> int | None:
    for line in inp.log_tail:
        if needle in line and (m := STEP_IN_TEXT.search(line)):
            return int(m.group(1))
    return None


def _has(inp: DiagnosisInput, needle: str) -> bool:
    return any(needle in line for line in inp.log_tail)


def _span(row: MetricRow) -> tuple[int, int]:
    first, _, last = row.steps.partition("-")
    return int(first), int(last or first)


def _onset_in(inp: DiagnosisInput, pred) -> int | None:
    """Earliest step where `pred(row)` holds.

    If the change happened inside the recent rows, they give the exact step.
    Otherwise it started before them: a detector flag inside the first matching
    summary bucket names the step, and failing that the bucket's first step is
    the best estimate.
    """
    if inp.recent and not pred(inp.recent[0]):
        for r in inp.recent:
            if pred(r):
                return _first_step(r)
    for r in inp.summary:
        if pred(r):
            lo, hi = _span(r)
            flagged = [int(m.group(1)) for f in inp.flags if (m := STEP_IN_TEXT.search(f))]
            inside = [s for s in flagged if lo <= s <= hi]
            return min(inside) if inside else lo
    return None


def classify(inp: DiagnosisInput) -> tuple[FailureClass, int | None]:
    lr_cfg = inp.config.get("lr")

    if _has(inp, "out of memory") or _has(inp, "MemoryError"):
        return "oom", _step_from_log(inp, "out of memory")
    if _has(inp, "termination notice") or inp.exit_code == 143:
        return "preemption", _step_from_log(inp, "termination notice")

    def lr_high(r: MetricRow) -> bool:
        hi = parse_cell(r.lr)[1]
        return bool(lr_cfg and hi is not None and hi > lr_cfg * LR_FACTOR)

    if any(lr_high(r) for r in inp.summary):
        return "lr_spike", _onset_in(inp, lr_high)

    def non_finite(r: MetricRow) -> bool:
        return any(t in r.loss for t in ("nan", "inf", "non-finite")) or any(
            t in r.grad_norm for t in ("nan", "inf", "non-finite")
        )

    if any(non_finite(r) for r in inp.summary):
        return "nan_loss", _onset_in(inp, non_finite)

    if _has(inp, "waiting for shard"):
        return "data_stall", _step_from_log(inp, "waiting for shard")
    means = [parse_cell(r.step_ms)[0] for r in inp.summary]
    means = [m for m in means if m]
    if means:
        typical = statistics.median(means)

        def slow(r: MetricRow) -> bool:
            hi = parse_cell(r.step_ms)[1]
            return bool(hi and typical and hi > typical * STALL_FACTOR)

        if any(slow(r) for r in inp.summary):
            return "data_stall", _onset_in(inp, slow)

    spike = next((f for f in inp.flags if f.startswith("loss jumped")), None)
    if spike and (m := STEP_IN_TEXT.search(spike)):
        return "bad_shard", int(m.group(1))

    return "healthy", None


class RuleDiagnoser:
    name = "rules"

    def diagnose(self, inp: DiagnosisInput) -> Diagnosis:
        cls, onset = classify(inp)
        return template(inp, cls, onset)
