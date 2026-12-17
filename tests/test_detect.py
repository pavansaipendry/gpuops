import math

from gpuops.detect import DetectorConfig, detect, first_bad_step, robust_z


def decaying(n: int, start: float = 3.0, end: float = 1.5, noise: float = 0.02) -> list[tuple[int, float]]:
    # Deterministic wobble so the MAD is not zero.
    return [(i + 1, start + (end - start) * i / n + noise * math.sin(i * 1.7)) for i in range(n)]


def kinds(anomalies):
    return [a.kind for a in anomalies]


def test_healthy_run_has_no_anomalies():
    loss = decaying(200)
    grad = [(s, 1.0 + 0.1 * math.sin(s)) for s, _ in loss]
    tput = [(s, 5000 + 100 * math.sin(s)) for s, _ in loss]
    assert detect({"loss": loss, "grad_norm": grad, "tokens_per_sec": tput}) == []


def test_single_spike_is_a_warning_not_divergence():
    loss = decaying(100)
    loss[60] = (61, 6.0)
    found = detect({"loss": loss})
    assert kinds(found) == ["loss_spike"]
    assert found[0].step == 61
    assert found[0].severity == "warning"
    assert found[0].baseline is not None and found[0].baseline < 3


def test_sustained_spike_is_divergence():
    loss = decaying(70) + [(s, 5.0 + 0.1 * (s % 3)) for s in range(71, 101)]
    found = detect({"loss": loss})
    assert kinds(found) == ["loss_divergence"]
    assert found[0].step == 71
    assert found[0].severity == "critical"
    assert first_bad_step(found) == 71


def test_nan_is_critical_and_reported_once():
    loss = decaying(50) + [(51, math.nan), (52, math.nan)]
    grad = [(s, 1.0) for s, _ in decaying(50)] + [(51, math.inf)]
    found = detect({"loss": loss, "grad_norm": grad})
    assert sorted(kinds(found)) == ["non_finite", "non_finite"]
    assert {a.value for a in found} == {"nan", "inf"}
    assert first_bad_step(found) == 51


def test_falling_loss_is_not_flagged():
    loss = decaying(50, start=4.0, end=3.0) + [(51, 0.5)]
    assert detect({"loss": loss}) == []


def test_throughput_drop():
    tput = [(s, 5000.0 + 50 * math.sin(s)) for s in range(1, 41)] + [(41, 400.0)]
    found = detect({"tokens_per_sec": tput})
    assert kinds(found) == ["throughput_drop"]
    assert found[0].step == 41


def test_stall_only_counts_while_running():
    loss = decaying(30)
    assert kinds(detect({"loss": loss}, running=True, seconds_since_last_metric=500)) == ["stalled"]
    assert detect({"loss": loss}, running=False, seconds_since_last_metric=500) == []
    assert detect({"loss": loss}, running=True, seconds_since_last_metric=5) == []


def test_stall_does_not_set_first_bad_step():
    found = detect({"loss": decaying(30)}, running=True, seconds_since_last_metric=500)
    assert first_bad_step(found) is None


def test_short_history_is_ignored():
    loss = [(1, 3.0), (2, 2.9), (3, 9.0)]
    assert detect({"loss": loss}) == []


def test_thresholds_are_configurable():
    loss = decaying(60)
    loss[40] = (41, loss[39][1] * 1.6)
    assert detect({"loss": loss}) == []
    loose = DetectorConfig(loss_z=3.0, loss_ratio=1.1)
    assert kinds(detect({"loss": loss}, config=loose)) == ["loss_spike"]


def test_robust_z_handles_flat_history():
    med, z = robust_z([2.0] * 10, 2.5)
    assert med == 2.0
    assert z > 10
