"""Fault injection for the training job.

Every run launched with a fault carries a ground-truth label: we know exactly
what went wrong and at which step. That is what makes the detector testable
and, later, what produces labelled data for the diagnosis model.

Kinds:
- lr_spike: the learning rate is multiplied by `factor` from `at_step` on
  (a bad schedule or a typo in a config).
- nan: the loss is scaled past float range at `at_step`, the way an fp16
  overflow without a loss scaler poisons the weights.
- stall: the data loader hangs for `seconds` at `at_step` (and the `stall_steps - 1`
  steps after it). With `quiet` it prints nothing, so the only trace is the step time.
- oom: the process dies with an out-of-memory error at `at_step`.
- bad_shard: batches are replaced with random tokens for `duration_steps`. With
  `fraction` below 1 only that share of each batch's rows is garbage.
- preemption: the process receives SIGTERM at `at_step`, like a reclaimed
  spot instance. The job saves a checkpoint on the way out.
"""

from __future__ import annotations

import os
import signal
import time
from dataclasses import dataclass

import torch


@dataclass
class Fault:
    kind: str
    at_step: int
    factor: float = 50.0
    duration_steps: int = 20
    seconds: float = 30.0
    stall_steps: int = 1
    fraction: float = 1.0
    quiet: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> Fault:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def active(self, step: int) -> bool:
        if self.kind == "bad_shard":
            return self.at_step <= step < self.at_step + self.duration_steps
        if self.kind == "lr_spike":
            return step >= self.at_step
        if self.kind == "stall":
            return self.at_step <= step < self.at_step + max(1, self.stall_steps)
        return step == self.at_step

    def lr_multiplier(self, step: int) -> float:
        return self.factor if self.kind == "lr_spike" and self.active(step) else 1.0

    def corrupt_batch(self, step: int, x: torch.Tensor, y: torch.Tensor, vocab: int, gen: torch.Generator):
        if self.kind == "bad_shard" and self.active(step):
            return corrupt_rows(x, y, vocab, gen, self.fraction)
        return x, y

    def before_step(self, step: int) -> None:
        if not self.active(step):
            return
        if self.kind == "stall":
            if not self.quiet:
                print(f"data loader: waiting for shard (step {step})", flush=True)
            time.sleep(self.seconds)
        elif self.kind == "oom":
            raise MemoryError(f"out of memory: tried to allocate 2.00 GiB at step {step}")
        elif self.kind == "preemption":
            print(f"received termination notice at step {step}", flush=True)
            os.kill(os.getpid(), signal.SIGTERM)

    def scale_loss(self, step: int, loss: torch.Tensor) -> torch.Tensor:
        if self.kind == "nan" and self.active(step):
            return loss * torch.tensor(float("inf"))
        return loss


def corrupt_rows(
    x: torch.Tensor, y: torch.Tensor, vocab: int, gen: torch.Generator, fraction: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace `fraction` of the batch's rows with random tokens (all of them at 1.0)."""
    if fraction >= 1.0:
        return torch.randint(0, vocab, x.shape, generator=gen), torch.randint(0, vocab, y.shape, generator=gen)
    n = max(1, round(x.shape[0] * fraction))
    x, y = x.clone(), y.clone()
    x[:n] = torch.randint(0, vocab, (n, x.shape[1]), generator=gen)
    y[:n] = torch.randint(0, vocab, (n, y.shape[1]), generator=gen)
    return x, y
