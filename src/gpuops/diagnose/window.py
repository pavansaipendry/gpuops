"""Build the diagnostician's input from a run, and render it as compact text.

The same builder feeds training data, evals and the live `diagnose_run` tool,
so the model always sees exactly the shape it was trained on. Everything here
is deterministic: the same run history gives the same text, byte for byte.
"""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from ..detect import detect
from .schema import ACTION_FOR, CLASS_GLOSSARY, DiagnosisInput, MetricRow

Series = Sequence[tuple[int, float]]

CONFIG_KEYS = (
    "lr",
    "batch_size",
    "block_size",
    "n_layer",
    "n_embd",
    "grad_clip",
    "weight_decay",
    "max_steps",
    "checkpoint_every",
)
STEP_LINE = re.compile(r"^step \d+ loss ")
# Checkpoint URIs carry machine-specific paths; the file name is all the model needs.
CKPT_URI = re.compile(r"\b[a-z][a-z0-9+.-]*://\S*/(ckpt-\d+\.pt)\b")
MAX_LOG_CHARS = 200
SLOW_FACTOR = 4.0
JUMP_FACTOR = 1.25
JUMP_HISTORY = 10
MAX_OUTLIER_GROUPS = 12


def _num(x: float) -> str:
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return f"{x:.4g}"


def _mean_max(values: Sequence[float]) -> str:
    if not values:
        return "-"
    finite = [v for v in values if math.isfinite(v)]
    bad = len(values) - len(finite)
    if not finite:
        return "nan" if any(math.isnan(v) for v in values) else "inf"
    mean = _num(statistics.fmean(finite))
    text = mean if len(finite) == 1 else f"{mean} ({_num(max(finite))})"
    return f"{text}, {bad} non-finite" if bad else text


def _lr(values: Sequence[float]) -> str:
    if not values:
        return "-"
    lo, hi = min(values), max(values)
    return _num(lo) if math.isclose(lo, hi, rel_tol=1e-9) else f"{_num(lo)}..{_num(hi)}"


def _rows(steps: list[int], by_step: Mapping[str, Mapping[int, float]], groups: list[list[int]]) -> list[MetricRow]:
    rows = []
    for group in groups:
        if not group:
            continue
        label = str(group[0]) if len(group) == 1 else f"{group[0]}-{group[-1]}"

        def vals(key: str, g: list[int] = group) -> list[float]:
            series = by_step.get(key, {})
            return [series[s] for s in g if s in series]

        rows.append(
            MetricRow(
                steps=label,
                loss=_mean_max(vals("loss")),
                grad_norm=_mean_max(vals("grad_norm")),
                lr=_lr(vals("lr")),
                step_ms=_mean_max([v * 1000 for v in vals("step_time")]),
            )
        )
    return rows


def _groups(points: list[tuple[int, float, float]]) -> list[list[tuple[int, float, float]]]:
    """Split (step, value, baseline) points into runs of consecutive steps."""
    out: list[list[tuple[int, float, float]]] = []
    for p in points:
        if out and p[0] == out[-1][-1][0] + 1:
            out[-1].append(p)
        else:
            out.append([p])
    return out


def _pick(groups: list[list[tuple[int, float, float]]]) -> list[list[tuple[int, float, float]]]:
    """The groups that stand out most in total (a long run of mild steps can outweigh one bad one), in step order."""
    ranked = sorted(groups, key=lambda g: sum(v / b - 1 for _, v, b in g), reverse=True)[:MAX_OUTLIER_GROUPS]
    return sorted(ranked, key=lambda g: g[0][0])


def _span_label(g: list[tuple[int, float, float]]) -> str:
    return f"step {g[0][0]}" if len(g) == 1 else f"steps {g[0][0]}-{g[-1][0]}"


def outlier_lines(by_step: Mapping[str, Mapping[int, float]]) -> list[str]:
    """Where single steps stand out: slow steps, and steps whose loss jumped above the steps before.

    The detector reports only the first event of each kind; this lists every notable one, so a
    reader can tell a lone blip from a run of bad steps, or a slow checkpoint from a stalled loader.
    """
    lines = []
    times = sorted((s, v * 1000) for s, v in by_step.get("step_time", {}).items() if math.isfinite(v))
    if len(times) >= JUMP_HISTORY:
        med = statistics.median(v for _, v in times)
        slow = [(s, v, med) for s, v in times if med > 0 and v > med * SLOW_FACTOR]
        if slow:
            parts = [
                f"{_span_label(g)} ({_num(g[0][1]) if len(g) == 1 else 'up to ' + _num(max(v for _, v, _ in g))} ms)"
                for g in _pick(_groups(slow))
            ]
            head = f"slow steps, over {SLOW_FACTOR:g}x the median step time of {_num(med)} ms: "
            lines.append(head + ", ".join(parts))
    losses = sorted(by_step.get("loss", {}).items())
    jumps = []
    for i in range(JUMP_HISTORY, len(losses)):
        step, v = losses[i]
        history = [x for _, x in losses[i - JUMP_HISTORY : i] if math.isfinite(x)]
        if not math.isfinite(v) or len(history) < JUMP_HISTORY // 2:
            continue
        base = statistics.median(history)
        if base > 0 and v > base * JUMP_FACTOR:
            jumps.append((step, v, base))
    if jumps:
        parts = []
        for g in _pick(_groups(jumps)):
            top = max(g, key=lambda p: p[1])
            peak = _num(top[1]) if len(g) == 1 else f"up to {_num(top[1])}"
            parts.append(f"{_span_label(g)} ({peak} against {_num(g[0][2])})")
        lines.append(f"loss above {JUMP_FACTOR:g}x the median of the {JUMP_HISTORY} steps before: " + ", ".join(parts))
    return lines


def _buckets(steps: list[int], n: int) -> list[list[int]]:
    if len(steps) <= n:
        return [[s] for s in steps]
    size = len(steps) / n
    return [steps[round(i * size) : round((i + 1) * size)] for i in range(n)]


def build_input(
    *,
    run_id: str,
    status: str,
    config: Mapping[str, Any],
    metrics: Mapping[str, Series],
    logs: Sequence[str],
    exit_code: int | None = None,
    until_step: int | None = None,
    seconds_since_last_metric: float | None = None,
    buckets: int = 10,
    recent: int = 8,
    log_lines: int = 12,
) -> DiagnosisInput:
    """Window a run's history and summarise it.

    `until_step` cuts the metrics there (logs must be cut by the caller, who
    knows which lines belong to which step). `status` is what an observer would
    see at that moment: 'running' for a cut in the middle of a run.
    """
    cut = {k: [(s, v) for s, v in series if until_step is None or s <= until_step] for k, series in metrics.items()}
    by_step = {k: dict(series) for k, series in cut.items()}
    steps = sorted(by_step.get("loss", {}))

    flags = [
        a.message
        for a in detect(
            {k: cut.get(k, []) for k in ("loss", "grad_norm", "tokens_per_sec")},
            running=status == "running",
            seconds_since_last_metric=seconds_since_last_metric,
        )
    ]

    tail = [CKPT_URI.sub(r"\1", line)[:MAX_LOG_CHARS] for line in logs if not STEP_LINE.match(line) and line.strip()]
    cfg = {k: config[k] for k in CONFIG_KEYS if k in config}
    return DiagnosisInput(
        run_id=run_id,
        status=status,  # type: ignore[arg-type]
        exit_code=exit_code,
        config=cfg,
        observed_steps=f"{steps[0]}-{steps[-1]}" if steps else "none",
        seconds_since_last_metric=seconds_since_last_metric,
        summary=_rows(steps, by_step, _buckets(steps, buckets)),
        recent=_rows(steps, by_step, [[s] for s in steps[-recent:]]),
        flags=flags,
        outliers=outlier_lines(by_step),
        log_tail=tail[-log_lines:],
    )


def _table(rows: Sequence[MetricRow]) -> list[str]:
    out = ["steps | loss | grad_norm | lr | step_ms"]
    out += [f"{r.steps} | {r.loss} | {r.grad_norm} | {r.lr} | {r.step_ms}" for r in rows]
    return out


def render(inp: DiagnosisInput) -> str:
    """The user message the model sees."""
    cfg = " ".join(f"{k}={v}" for k, v in inp.config.items())
    lines = [
        f"Run {inp.run_id}: status {inp.status}, exit code {inp.exit_code if inp.exit_code is not None else 'none'}",
        f"Config: {cfg or 'unknown'}",
        f"Observed steps: {inp.observed_steps}",
    ]
    if inp.seconds_since_last_metric is not None:
        lines.append(f"Seconds since the last metric: {inp.seconds_since_last_metric:.0f}")
    lines += ["", "Summary, mean (max) per bucket:", *_table(inp.summary)]
    lines += ["", "Most recent steps:", *_table(inp.recent)]
    lines += ["", "Detector flags:", *([f"- {f}" for f in inp.flags] or ["- none"])]
    lines += ["", "Outlier steps:", *([f"- {o}" for o in inp.outliers] or ["- none"])]
    lines += ["", "Last log lines (per-step metric lines removed):", *(inp.log_tail or ["(none)"])]
    return "\n".join(lines)


def _glossary() -> str:
    return "\n".join(f"- {c}: {CLASS_GLOSSARY[c]}. Action: {ACTION_FOR[c]}" for c in CLASS_GLOSSARY)


SYSTEM_PROMPT = f"""You diagnose machine learning training runs. You get one run's config, a summary of its metrics, \
the most recent steps, the findings of a statistical detector and the last log lines. Decide what is happening and \
answer with one JSON object and nothing else.

Failure classes and the one correct action for each:
{_glossary()}

Fields:
- failure_class: one of the classes above.
- onset_step: the first step where the failure shows in the data, or null when healthy.
- evidence: 1 to 4 short facts taken from the input. Each must cite a step or a value that appears in the input.
- root_cause: one or two sentences on why the run is in this state.
- action: the action listed for the class.
- recommended_action: one or two concrete sentences, such as which checkpoint to roll back to or what to change.
- confidence: a number from 0 to 1.

The detector can miss things and can fire on noise, so weigh it against the raw numbers and the logs. \
A run with no anomalies, finite loss and no errors in its logs is healthy."""
