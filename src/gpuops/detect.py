"""Deterministic anomaly detection over a run's metric series.

Detection is plain statistics so it is cheap, explainable and testable. The
language model only comes in later, to explain what the detector found.

Rules:
- non_finite: any NaN or Inf in loss or grad_norm.
- loss_spike: loss far above its rolling median, measured as a robust z-score
  (median and MAD over the previous `window` steps).
- loss_divergence: the spike does not come back down for `sustain` steps.
- grad_norm_spike: same robust z-score on the gradient norm.
- throughput_drop: tokens/sec falls below a fraction of its rolling median.
- stalled: a running job has not reported a metric for `stall_seconds`.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from .models import Anomaly, encode_value

Series = Sequence[tuple[int, float]]

MAD_SCALE = 1.4826  # makes MAD comparable to a standard deviation for normal data


@dataclass(frozen=True)
class DetectorConfig:
    window: int = 20
    min_history: int = 10
    loss_z: float = 6.0
    loss_ratio: float = 1.5
    sustain: int = 5
    grad_z: float = 8.0
    throughput_ratio: float = 0.3
    stall_seconds: float = 120.0


def robust_z(history: Sequence[float], value: float) -> tuple[float, float]:
    """(median, z-score of `value` against `history`), using MAD for scale."""
    med = statistics.median(history)
    mad = statistics.median(abs(x - med) for x in history)
    # A perfectly flat history would give MAD 0; fall back to a small relative scale.
    scale = MAD_SCALE * mad or max(abs(med) * 0.01, 1e-8)
    return med, (value - med) / scale


def _non_finite(metric: str, series: Series) -> list[Anomaly]:
    for step, value in series:
        if not math.isfinite(value):
            return [
                Anomaly(
                    kind="non_finite",
                    metric=metric,
                    step=step,
                    value=encode_value(value),
                    severity="critical",
                    message=f"{metric} became {encode_value(value)} at step {step}",
                )
            ]
    return []


def _spikes(metric: str, series: Series, cfg: DetectorConfig, z_limit: float, ratio: float | None) -> list[int]:
    """Indices of points that spike above the trailing window."""
    hits: list[int] = []
    values = [v for _, v in series]
    for i in range(cfg.min_history, len(series)):
        value = values[i]
        if not math.isfinite(value):
            break
        history = [v for v in values[max(0, i - cfg.window) : i] if math.isfinite(v)]
        if len(history) < cfg.min_history:
            continue
        med, z = robust_z(history, value)
        if z >= z_limit and (ratio is None or value >= med * ratio):
            hits.append(i)
    return hits


def detect(
    metrics: dict[str, Series],
    *,
    running: bool = False,
    seconds_since_last_metric: float | None = None,
    config: DetectorConfig | None = None,
) -> list[Anomaly]:
    """Run every rule and return the anomalies, earliest step first."""
    cfg = config or DetectorConfig()
    found: list[Anomaly] = []

    for metric in ("loss", "grad_norm"):
        found += _non_finite(metric, metrics.get(metric, []))

    loss = list(metrics.get("loss", []))
    hits = _spikes("loss", loss, cfg, cfg.loss_z, cfg.loss_ratio)
    if hits:
        first = hits[0]
        step, value = loss[first]
        history = [v for _, v in loss[max(0, first - cfg.window) : first]]
        med, z = robust_z(history, value)
        # Sustained means the following `sustain` points all stay above the old baseline's spike bar.
        tail = [v for _, v in loss[first : first + cfg.sustain]]
        sustained = len(tail) >= cfg.sustain and all((not math.isfinite(v)) or v >= med * cfg.loss_ratio for v in tail)
        found.append(
            Anomaly(
                kind="loss_divergence" if sustained else "loss_spike",
                metric="loss",
                step=step,
                value=encode_value(value),
                baseline=med,
                zscore=round(z, 2),
                severity="critical" if sustained else "warning",
                message=(
                    f"loss jumped to {value:.4g} at step {step} against a recent median of {med:.4g}"
                    + (f" and stayed high for {cfg.sustain}+ steps" if sustained else "")
                ),
            )
        )

    grad = list(metrics.get("grad_norm", []))
    ghits = _spikes("grad_norm", grad, cfg, cfg.grad_z, None)
    if ghits:
        step, value = grad[ghits[0]]
        history = [v for _, v in grad[max(0, ghits[0] - cfg.window) : ghits[0]]]
        med, z = robust_z(history, value)
        found.append(
            Anomaly(
                kind="grad_norm_spike",
                metric="grad_norm",
                step=step,
                value=encode_value(value),
                baseline=med,
                zscore=round(z, 2),
                severity="warning",
                message=f"gradient norm hit {value:.4g} at step {step} against a recent median of {med:.4g}",
            )
        )

    tput = list(metrics.get("tokens_per_sec", []))
    for i in range(cfg.min_history, len(tput)):
        history = [v for _, v in tput[max(0, i - cfg.window) : i]]
        med = statistics.median(history)
        step, value = tput[i]
        if med > 0 and value < med * cfg.throughput_ratio:
            found.append(
                Anomaly(
                    kind="throughput_drop",
                    metric="tokens_per_sec",
                    step=step,
                    value=encode_value(value),
                    baseline=med,
                    severity="warning",
                    message=(
                        f"throughput fell to {value:.4g} tokens/s at step {step} from a recent median of {med:.4g}"
                    ),
                )
            )
            break

    if running and seconds_since_last_metric is not None and seconds_since_last_metric >= cfg.stall_seconds:
        last_step = max((s for s, _ in loss), default=None)
        found.append(
            Anomaly(
                kind="stalled",
                metric="step",
                step=last_step,
                severity="critical",
                message=f"no metrics for {seconds_since_last_metric:.0f}s while the job is running",
            )
        )

    found.sort(key=lambda a: (a.step is None, a.step if a.step is not None else 0))
    return found


def first_bad_step(anomalies: Sequence[Anomaly]) -> int | None:
    steps = [a.step for a in anomalies if a.step is not None and a.kind != "stalled"]
    return min(steps) if steps else None
