"""The built-in training job: a char-level GPT that reports to gpuops.

    python -m gpuops.job.train --run-id run-123 --config '{...}' \\
        --checkpoint-prefix file:///.../runs/run-123 --ingest-url http://127.0.0.1:8765

The ingest token comes from GPUOPS_INGEST_TOKEN. Without --ingest-url the job
still trains and prints its metrics, which is handy for poking at it by hand.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import signal
import sys
import time

import torch

from gpuops import artifacts
from gpuops.models import TrainConfig

from .client import IngestClient
from .data import CharTokenizer, make_corpus
from .faults import Fault, corrupt_rows
from .model import TinyGPT

EXIT_PREEMPTED = 143


class Trainer:
    def __init__(
        self,
        run_id: str,
        config: TrainConfig,
        *,
        checkpoint_prefix: str | None,
        client: IngestClient | None,
        fault: Fault | None = None,
    ) -> None:
        self.run_id = run_id
        self.cfg = config
        self.prefix = checkpoint_prefix.rstrip("/") if checkpoint_prefix else None
        self.client = client
        self.fault = fault
        self.stop_requested = False

        torch.manual_seed(config.seed)
        text = make_corpus(config.corpus_chars, seed=config.seed)
        self.tok = CharTokenizer(text)
        self.data = torch.tensor(self.tok.encode(text), dtype=torch.long)
        self.model = TinyGPT(self.tok.vocab_size, config.block_size, config.n_layer, config.n_head, config.n_embd)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.step = 0
        self.last_loss: float | None = None

    # -- checkpoints ------------------------------------------------------------

    def resume(self, uri: str, expected_sha256: str | None) -> None:
        blob = artifacts.read_bytes(uri)
        if expected_sha256 and artifacts.sha256(blob) != expected_sha256:
            raise SystemExit(f"checkpoint {uri} failed its integrity check")
        state = torch.load(io.BytesIO(blob), weights_only=True)
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optim"])
        self.step = int(state["step"])
        for group in self.opt.param_groups:
            group["lr"] = self.cfg.lr
        print(f"resumed from step {self.step} ({uri})", flush=True)

    def save_checkpoint(self) -> None:
        if self.prefix is None:
            return
        buf = io.BytesIO()
        torch.save({"model": self.model.state_dict(), "optim": self.opt.state_dict(), "step": self.step}, buf)
        blob = buf.getvalue()
        uri = f"{self.prefix}/ckpt-{self.step:07d}.pt"
        artifacts.write_bytes(uri, blob)
        digest = artifacts.sha256(blob)
        print(f"checkpoint step {self.step} -> {uri}", flush=True)
        if self.client is not None:
            loss = self.last_loss if self.last_loss is not None and math.isfinite(self.last_loss) else None
            self.client.checkpoint(self.step, loss, uri, digest, len(blob))

    # -- training -----------------------------------------------------------------

    def batch(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Seeded by step so a resumed run sees the same data it would have seen.
        gen = torch.Generator().manual_seed(self.cfg.seed * 1_000_003 + step)
        ix = torch.randint(len(self.data) - self.cfg.block_size - 1, (self.cfg.batch_size,), generator=gen)
        x = torch.stack([self.data[i : i + self.cfg.block_size] for i in ix])
        y = torch.stack([self.data[i + 1 : i + 1 + self.cfg.block_size] for i in ix])
        if self.cfg.hard_batch_prob and self._noise(step).random() < self.cfg.hard_batch_prob:
            x, y = corrupt_rows(x, y, self.tok.vocab_size, gen, self.cfg.hard_batch_frac)
        if self.fault is not None:
            x, y = self.fault.corrupt_batch(step, x, y, self.tok.vocab_size, gen)
        return x, y

    def _noise(self, step: int) -> random.Random:
        # Seeded by step, like the data, so a resumed run gets the same noise.
        return random.Random(self.cfg.seed * 7_919 + step * 31 + 5)

    def background_wait(self, step: int) -> None:
        """Waits a healthy cluster adds: a sync before each checkpoint, and the odd slow step."""
        cfg = self.cfg
        rng = random.Random(self.cfg.seed * 104_729 + step)
        wait = 0.0
        if cfg.ckpt_pause_s and step % cfg.checkpoint_every == 0:
            wait += cfg.ckpt_pause_s * rng.uniform(0.4, 1.0)
        if cfg.hiccup_prob and rng.random() < cfg.hiccup_prob:
            wait += cfg.hiccup_max_s * rng.uniform(0.2, 1.0)
        if wait:
            time.sleep(wait)

    def train(self) -> int:
        cfg = self.cfg
        print(
            f"run {self.run_id}: {self.model.num_params():,} params, vocab {self.tok.vocab_size}, "
            f"steps {self.step + 1}..{cfg.max_steps}",
            flush=True,
        )
        max_norm = cfg.grad_clip if cfg.grad_clip is not None else float("inf")
        while self.step < cfg.max_steps:
            step = self.step + 1
            t0 = time.perf_counter()
            self.background_wait(step)
            if self.fault is not None:
                self.fault.before_step(step)
            if self.stop_requested:
                return self._stop()
            lr = cfg.lr * (self.fault.lr_multiplier(step) if self.fault else 1.0)
            for group in self.opt.param_groups:
                group["lr"] = lr

            x, y = self.batch(step)
            _, loss = self.model(x, y)
            assert loss is not None
            if self.fault is not None:
                loss = self.fault.scale_loss(step, loss)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm))
            self.opt.step()

            self.step = step
            self.last_loss = float(loss.item())
            dt = time.perf_counter() - t0
            if step % cfg.log_every == 0 or step == cfg.max_steps:
                metrics = {
                    "loss": self.last_loss,
                    "grad_norm": grad_norm,
                    "lr": lr,
                    "step_time": dt,
                    "tokens_per_sec": cfg.batch_size * cfg.block_size / max(dt, 1e-9),
                }
                print(
                    f"step {step} loss {self.last_loss:.4f} grad_norm {grad_norm:.3g} lr {lr:.3g} "
                    f"step_time {dt * 1000:.1f}ms",
                    flush=True,
                )
                if self.client is not None:
                    self.client.metric(step, metrics)
                    if step % cfg.flush_every == 0:
                        self.client.flush()
            if step % cfg.checkpoint_every == 0:
                self.save_checkpoint()
            if self.stop_requested:
                return self._stop()

        if self.step % cfg.checkpoint_every != 0:
            self.save_checkpoint()
        if self.client is not None:
            self.client.close()
        print(f"run {self.run_id}: finished at step {self.step}, loss {self.last_loss:.4f}", flush=True)
        return 0

    def _stop(self) -> int:
        print(f"run {self.run_id}: stopping at step {self.step} on SIGTERM, saving a checkpoint", flush=True)
        if self.step > 0:
            self.save_checkpoint()
        if self.client is not None:
            self.client.close()
        return EXIT_PREEMPTED


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", default="{}", help="TrainConfig as JSON")
    parser.add_argument("--fault", default=None, help="FaultSpec as JSON")
    parser.add_argument("--checkpoint-prefix", default=None)
    parser.add_argument("--ingest-url", default=None)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--resume-sha256", default=None)
    args = parser.parse_args(argv)

    torch.set_num_threads(max(1, int(os.environ.get("GPUOPS_TORCH_THREADS", "1"))))
    config = TrainConfig.model_validate_json(args.config)
    fault = Fault.from_dict(json.loads(args.fault)) if args.fault else None
    client = None
    if args.ingest_url:
        token = os.environ.get("GPUOPS_INGEST_TOKEN", "")
        client = IngestClient(args.ingest_url, args.run_id, token)

    trainer = Trainer(args.run_id, config, checkpoint_prefix=args.checkpoint_prefix, client=client, fault=fault)

    def on_sigterm(signum: int, _frame: object) -> None:
        trainer.stop_requested = True

    signal.signal(signal.SIGTERM, on_sigterm)
    if args.resume_from:
        trainer.resume(args.resume_from, args.resume_sha256)
    return trainer.train()


if __name__ == "__main__":
    sys.exit(main())
