"""A Hugging Face `Trainer` callback that reports the run to gpuops.

    from gpuops_reporter.hf import GpuopsCallback

    trainer = Trainer(model=model, args=args, train_dataset=ds, callbacks=[GpuopsCallback()])
    trainer.train()

It reads GPUOPS_INGEST_URL, GPUOPS_RUN_ID and GPUOPS_INGEST_TOKEN (see `gpuops register` or the
register_run tool) and reports from the main process only. What it sends:

- the hyperparameters the Trainer knows (learning rate, global batch size, max steps, gradient
  clipping, weight decay, save interval) when training begins;
- every `on_log`: loss, grad_norm, learning rate (as `lr`), step time, tokens per second when
  `include_num_input_tokens_seen` is on, and eval metrics under their own names;
- every checkpoint directory the Trainer saves;
- how the run ended, with the traceback when it crashes.

If someone cancels the run in gpuops, training stops at the next step.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from .core import Reporter, _warn

# Keys the Trainer logs once at the very end, summarising the whole run rather than a step.
_SUMMARY_KEYS = frozenset({"train_runtime", "train_samples_per_second", "train_steps_per_second", "total_flos"})
_RENAME = {"learning_rate": "lr"}


def _directory_size(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(root, name))
    return total


def config_from_args(args: TrainingArguments, state: TrainerState) -> dict[str, Any]:
    """The hyperparameters gpuops can show the diagnostician, from a Trainer's arguments."""
    config: dict[str, Any] = {
        "lr": args.learning_rate,
        "batch_size": args.per_device_train_batch_size * args.gradient_accumulation_steps * max(1, args.world_size),
        "weight_decay": args.weight_decay,
    }
    if state.max_steps and state.max_steps > 0:
        config["max_steps"] = state.max_steps
    if args.max_grad_norm and args.max_grad_norm > 0:
        config["grad_clip"] = args.max_grad_norm
    if str(getattr(args.save_strategy, "value", args.save_strategy)) == "steps" and args.save_steps >= 1:
        config["checkpoint_every"] = int(args.save_steps)
    return config


class GpuopsCallback(TrainerCallback):
    """Reports a `Trainer` run to gpuops. Pass a `Reporter` to configure it; by default one is built
    from the environment."""

    def __init__(self, reporter: Reporter | None = None) -> None:
        self.reporter = reporter or Reporter()
        self._loss: float | None = None
        self._told_to_stop = False

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        if not state.is_world_process_zero:
            self.reporter.enabled = False
            return
        try:
            self.reporter.start(config_from_args(args, state), framework="transformers")
        except Exception as exc:  # never let reporting break training
            _warn(f"could not start: {exc!r}")

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not logs or _SUMMARY_KEYS & logs.keys():
            return
        values = {_RENAME.get(k, k): v for k, v in logs.items()}
        if isinstance(values.get("loss"), int | float):
            self._loss = float(values["loss"])
        tokens = getattr(state, "num_input_tokens_seen", 0) or None
        try:
            self.reporter.metrics(state.global_step, values, tokens_seen=tokens)
        except Exception as exc:
            _warn(f"could not record metrics: {exc!r}")

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any) -> None:
        if self.reporter.should_stop:
            control.should_training_stop = True
            if not self._told_to_stop:
                self._told_to_stop = True
                self.reporter.log(f"stopping at step {state.global_step}: the run was cancelled in gpuops")

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any) -> None:
        path = os.path.abspath(os.path.join(args.output_dir, f"checkpoint-{state.global_step}"))
        if not os.path.isdir(path):
            return
        try:
            self.reporter.checkpoint(state.global_step, path, loss=self._loss, size_bytes=_directory_size(path))
        except Exception as exc:
            _warn(f"could not record a checkpoint: {exc!r}")

    def on_train_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        self.reporter.finish("succeeded")
