"""Small hand-made run histories, one per failure class, in the same shape a real run produces."""

from __future__ import annotations

from typing import Any

CONFIG = {
    "lr": 0.003,
    "batch_size": 16,
    "block_size": 32,
    "n_layer": 2,
    "n_embd": 32,
    "grad_clip": None,
    "weight_decay": 0.0,
    "max_steps": 120,
    "checkpoint_every": 25,
}
ONSET = 60


def history(kind: str | None, steps: int = 120) -> dict[str, Any]:
    """Metric series, log lines and exit code for a run that hits `kind` at step ONSET."""
    metrics: dict[str, list[tuple[int, float]]] = {
        k: [] for k in ("loss", "grad_norm", "lr", "step_time", "tokens_per_sec")
    }
    logs: list[str] = []
    exit_code = 0
    last = steps
    if kind in ("oom", "preemption"):
        last = ONSET - 1
    for s in range(1, last + 1):
        loss = 3.0 - 0.01 * s
        gn, lr, dt = 1.0 + 0.01 * (s % 3), CONFIG["lr"], 0.05
        if kind == "lr_spike" and s >= ONSET:
            lr, loss, gn = CONFIG["lr"] * 60, 7.5 + 0.1 * (s % 2), 40.0
        if kind == "nan" and s >= ONSET:
            loss, gn = float("nan"), float("nan")
        if kind == "stall" and s == ONSET:
            dt = 4.0
        if kind == "bad_shard" and ONSET <= s < ONSET + 15:
            loss = 9.0
        metrics["loss"].append((s, loss))
        metrics["grad_norm"].append((s, gn))
        metrics["lr"].append((s, lr))
        metrics["step_time"].append((s, dt))
        metrics["tokens_per_sec"].append((s, 16 * 32 / dt))
        if kind == "stall" and s == ONSET:
            logs.append(f"data loader: waiting for shard (step {s})")
        logs.append(f"step {s} loss {loss:.4f} grad_norm {gn:.3g} lr {lr:.3g} step_time {dt * 1000:.1f}ms")
        if s % CONFIG["checkpoint_every"] == 0:
            logs.append(f"checkpoint step {s} -> file:///tmp/scratch-123/run/ckpt-{s:07d}.pt")
    if kind == "oom":
        logs.append(f"MemoryError: out of memory: tried to allocate 2.00 GiB at step {ONSET}")
        exit_code = 1
    if kind == "preemption":
        logs.append(f"received termination notice at step {ONSET}")
        logs.append(f"run r: stopping at step {ONSET} on SIGTERM, saving a checkpoint")
        exit_code = 143
    return {"metrics": metrics, "logs": logs, "exit_code": exit_code}


EXPECTED = {
    None: "healthy",
    "lr_spike": "lr_spike",
    "nan": "nan_loss",
    "stall": "data_stall",
    "oom": "oom",
    "preemption": "preemption",
    "bad_shard": "bad_shard",
}
