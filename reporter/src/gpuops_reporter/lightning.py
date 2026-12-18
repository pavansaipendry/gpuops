"""A PyTorch Lightning callback that reports the run to gpuops.

    from gpuops_reporter.lightning import GpuopsCallback

    trainer = L.Trainer(max_steps=10_000, callbacks=[GpuopsCallback()])
    trainer.fit(model, datamodule)

It reads GPUOPS_INGEST_URL, GPUOPS_RUN_ID and GPUOPS_INGEST_TOKEN and reports from global rank 0
only. Every `log_every_n_steps` optimizer steps it sends the training loss, the learning rate, the
gradient norm (measured after unscaling, before the optimizer step) and the step time. Checkpoints
that ModelCheckpoint writes are reported with their paths. An exception, including the
SIGTERMException Lightning raises on preemption, marks the run failed with its traceback.

The loss is the first of `loss_keys` found in `trainer.callback_metrics` (what you `self.log`), else
the loss `training_step` returned. If someone cancels the run in gpuops, `trainer.should_stop` is set
and Lightning stops at the end of the current step.

With FSDP or other sharded strategies each rank holds only part of the gradients, so the gradient
norm reported is rank 0's share; pass `grad_norm=False` to leave it out.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Sequence
from typing import Any

import torch

try:
    import lightning.pytorch as pl
except ImportError:  # the older package name
    import pytorch_lightning as pl  # type: ignore[no-redef]

from .core import Reporter, _number, _warn


def _first_lr(trainer: pl.Trainer) -> float | None:
    for optimizer in trainer.optimizers:
        for group in optimizer.param_groups:
            return _number(group.get("lr"))
    return None


def _total_grad_norm(module: torch.nn.Module) -> float | None:
    norms = [p.grad.detach().norm(2) for p in module.parameters() if p.grad is not None]
    if not norms:
        return None
    return float(torch.linalg.vector_norm(torch.stack([n.float() for n in norms]), 2))


def config_from_trainer(trainer: pl.Trainer, module: pl.LightningModule) -> dict[str, Any]:
    """The hyperparameters gpuops can show the diagnostician, from the trainer and its optimizer."""
    config: dict[str, Any] = {}
    if trainer.optimizers:
        group = trainer.optimizers[0].param_groups[0]
        config["lr"] = group.get("initial_lr", group.get("lr"))
        config["weight_decay"] = group.get("weight_decay")
    if trainer.max_steps and trainer.max_steps > 0:
        config["max_steps"] = trainer.max_steps
    else:
        with contextlib.suppress(ValueError, TypeError, OverflowError, RuntimeError):
            config["max_steps"] = int(trainer.estimated_stepping_batches)
    if trainer.gradient_clip_val:
        config["grad_clip"] = trainer.gradient_clip_val
    batch_size = getattr(getattr(trainer, "datamodule", None), "batch_size", None)
    batch_size = batch_size or getattr(module.hparams, "batch_size", None)
    if batch_size:
        config["batch_size"] = int(batch_size) * trainer.accumulate_grad_batches * max(1, trainer.world_size)
    for cb in trainer.checkpoint_callbacks:
        every = getattr(cb, "_every_n_train_steps", 0)
        if every:
            config["checkpoint_every"] = every
            break
    return config


class GpuopsCallback(pl.Callback):
    """Reports a Lightning run to gpuops. Pass a `Reporter` to configure it; by default one is built
    from the environment."""

    def __init__(
        self,
        reporter: Reporter | None = None,
        *,
        loss_keys: Sequence[str] = ("train_loss", "loss", "train/loss"),
        grad_norm: bool = True,
        every_n_steps: int | None = None,
    ) -> None:
        self.reporter = reporter or Reporter()
        self.loss_keys = tuple(loss_keys)
        self.track_grad_norm = grad_norm
        self.every_n_steps = every_n_steps
        self._grad_norm: float | None = None
        self._reported_step = -1
        self._seen_checkpoints: set[str] = set()
        self._told_to_stop = False

    def _every(self, trainer: pl.Trainer) -> int:
        return max(1, self.every_n_steps or trainer.log_every_n_steps or 1)

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not trainer.is_global_zero:
            self.reporter.enabled = False

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        try:
            self.reporter.start(config_from_trainer(trainer, pl_module), framework="lightning")
        except Exception as exc:  # never let reporting break training
            _warn(f"could not start: {exc!r}")

    def on_before_optimizer_step(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, optimizer: torch.optim.Optimizer
    ) -> None:
        # global_step counts finished optimizer steps, so the step about to happen is global_step + 1.
        if self.track_grad_norm and self.reporter.enabled and (trainer.global_step + 1) % self._every(trainer) == 0:
            try:
                self._grad_norm = _total_grad_norm(pl_module)
            except Exception as exc:
                self.track_grad_norm = False
                _warn(f"not tracking the gradient norm: {exc!r}")

    def on_train_batch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        if not self.reporter.enabled:
            return
        self._poll_checkpoints(trainer)
        step = trainer.global_step
        if self.reporter.should_stop and not self._told_to_stop:
            self._told_to_stop = True
            trainer.should_stop = True
            self.reporter.log(f"stopping at step {step}: the run was cancelled in gpuops")
        # With gradient accumulation this hook runs once per micro-batch; report once per optimizer step.
        if step == self._reported_step or step == 0 or step % self._every(trainer):
            return
        self._reported_step = step
        values: dict[str, Any] = {}
        loss = self._loss(trainer, outputs)
        if loss is not None:
            values["loss"] = loss
        if (lr := _first_lr(trainer)) is not None:
            values["lr"] = lr
        if self._grad_norm is not None:
            values["grad_norm"] = self._grad_norm
            self._grad_norm = None
        try:
            self.reporter.metrics(step, values)
        except Exception as exc:
            _warn(f"could not record metrics: {exc!r}")

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if self.reporter.enabled:
            self._poll_checkpoints(trainer)

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if self.reporter.enabled:
            self._poll_checkpoints(trainer)
            self.reporter.finish("succeeded")

    def on_exception(self, trainer: pl.Trainer, pl_module: pl.LightningModule, exception: BaseException) -> None:
        if self.reporter.enabled:
            self.reporter.fail(type(exception), exception, exception.__traceback__)

    # -- helpers ---------------------------------------------------------------------------

    def _loss(self, trainer: pl.Trainer, outputs: Any) -> float | None:
        metrics = trainer.callback_metrics
        for key in self.loss_keys:
            if key in metrics and (value := _number(metrics[key])) is not None:
                return value
        raw = outputs.get("loss") if isinstance(outputs, dict) else outputs
        value = _number(raw.detach() if isinstance(raw, torch.Tensor) else raw)
        # Lightning hands this hook the loss divided by accumulate_grad_batches; undo that.
        return None if value is None else value * trainer.accumulate_grad_batches

    def _poll_checkpoints(self, trainer: pl.Trainer) -> None:
        """Report checkpoint files ModelCheckpoint has written since the last look. Lightning tells only
        its loggers about a save, so read what the checkpoint callbacks record about their last one."""
        for cb in trainer.checkpoint_callbacks:
            path = getattr(cb, "_last_checkpoint_saved", "") or getattr(cb, "last_model_path", "")
            if not path or path in self._seen_checkpoints or not os.path.exists(path):
                continue
            self._seen_checkpoints.add(path)
            step = getattr(cb, "_last_global_step_saved", None) or trainer.global_step
            try:
                size = os.path.getsize(path) if os.path.isfile(path) else None
                self.reporter.checkpoint(step, os.path.abspath(path), size_bytes=size)
            except Exception as exc:
                _warn(f"could not record a checkpoint: {exc!r}")
