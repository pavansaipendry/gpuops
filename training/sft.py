"""QLoRA fine-tune of a small instruct model into the gpuops diagnostician.

Data-parallel across every GPU in the machine with torchrun (DDP). Each GPU
holds its own 4-bit copy of the base model plus the LoRA weights, works on its
own slice of each batch, and gradients are averaged with NCCL all-reduce:

    torchrun --standalone --nproc_per_node=4 training/sft.py --data data/diagnosis/sft --out training/out

One GPU works the same way without torchrun. The global batch (per-GPU batch x
GPUs x accumulation steps) is held at --global-batch whatever the GPU count, so
1, 2 or 4 GPUs train the same model with the same hyperparameters, and only the
wall-clock time changes. `training/modal_app.py` runs this on Modal.

Then merge the adapter into the base weights so llama.cpp can convert it:

    python training/sft.py merge --out training/out

The base model defaults to Llama 3.2 3B Instruct. It is gated on Hugging Face:
accept its license on the model page with your own account, and make your
token available as HF_TOKEN (on Modal, as the `huggingface` secret). Any chat
model with a chat template works; pass --model.

--bench N trains for N optimizer steps only, skips eval and saving, and writes
steady-state throughput (after the first few steps) to bench.json. It is how
the scaling table in the README is measured.

Training data is the chat-format SFT split from `gpuops.diagnose.dataset sft`.
Each example becomes a prompt (system + window) and a completion (the JSON
diagnosis), and the loss is taken on the completion only, so the model learns
to answer, not to repeat the window back.

--smoke runs a few steps on the CPU with no quantization, to check the code
path without a GPU (with torchrun it uses the gloo backend). It says nothing
about quality.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gpuops.diagnose.chat_date import PROMPT_DATE, pin_chat_date  # noqa: E402

DEFAULT_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
BENCH_SKIP = 5  # steps left out of the bench timing (CUDA warmup, allocator growth)


def dist_env() -> tuple[int, int, int]:
    """(world size, global rank, local rank) as set by torchrun; one process otherwise."""
    return int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0))


def grad_accum_for(global_batch: int, per_device: int, world: int) -> int:
    """Accumulation steps that keep the global batch fixed as GPUs are added."""
    per_step = per_device * world
    if global_batch % per_step:
        raise SystemExit(
            f"--global-batch {global_batch} is not a multiple of per-GPU batch {per_device} x {world} GPUs"
        )
    return global_batch // per_step


def load_split(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Chat examples -> prompt/completion pairs (TRL's conversational prompt-completion format)."""
    rows = []
    with path.open() as fh:
        for line in fh:
            ex = json.loads(line)
            msgs = ex["messages"]
            if msgs[-1]["role"] != "assistant":
                raise ValueError(f"{ex['id']}: the last message must be the assistant's answer")
            rows.append({"prompt": msgs[:-1], "completion": msgs[-1:]})
            if limit and len(rows) >= limit:
                break
    return rows


# Trainer log keys -> the metric names gpuops' anomaly checks read.
INGEST_KEYS = {"loss": "loss", "grad_norm": "grad_norm", "learning_rate": "lr", "eval_loss": "eval_loss"}


def ingest_metrics(logs: dict[str, Any], dt: float | None, tokens_per_step: float) -> dict[str, float]:
    """One trainer log line as gpuops metrics. Non-numbers are dropped; NaN is kept, it is the signal."""
    out = {name: float(logs[key]) for key, name in INGEST_KEYS.items() if isinstance(logs.get(key), (int, float))}
    if dt and "loss" in out:
        out["step_time"] = dt
        if tokens_per_step:
            out["tokens_per_sec"] = tokens_per_step / dt
    return out


def ingest_reporter(rank: int) -> Any:
    """When gpuops launched this run, a callback that sends the trainer's logs to its ingest API.

    Only rank 0 reports. The run id, URL and token come from the environment (GPUOPS_RUN_ID,
    GPUOPS_INGEST_URL, GPUOPS_INGEST_TOKEN), so a plain `torchrun training/sft.py` reports nothing.
    """
    run_id, url = os.environ.get("GPUOPS_RUN_ID"), os.environ.get("GPUOPS_INGEST_URL")
    if rank != 0 or not run_id or not url:
        return None
    from transformers import TrainerCallback

    from gpuops.job.client import IngestClient

    class Reporter(TrainerCallback):
        def __init__(self) -> None:
            self.client = IngestClient(url, run_id, os.environ.get("GPUOPS_INGEST_TOKEN", ""))
            self.tokens_per_step = 0.0
            self.last: tuple[int, float] | None = None

        def on_train_begin(self, *_: Any, **__: Any) -> None:
            self.last = (0, time.perf_counter())

        def on_log(self, _args: Any, state: Any, _control: Any, logs: dict[str, Any] | None = None, **__: Any) -> None:
            now, step = time.perf_counter(), int(state.global_step)
            dt = None
            if self.last is not None and step > self.last[0]:
                dt = (now - self.last[1]) / (step - self.last[0])
            if "loss" in (logs or {}):
                self.last = (step, now)
            metrics = ingest_metrics(logs or {}, dt, self.tokens_per_step)
            if metrics:
                self.client.metric(step, metrics)
                self.client.flush()

        def on_train_end(self, *_: Any, **__: Any) -> None:
            self.client.flush()

    return Reporter()


def train(args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    world, rank, local_rank = dist_env()
    grad_accum = grad_accum_for(args.global_batch, args.batch_size, world)
    token = os.environ.get("HF_TOKEN")
    limit = 16 if args.smoke else None
    train_ds = Dataset.from_list(load_split(args.data / "train.jsonl", limit))
    eval_ds = Dataset.from_list(load_split(args.data / "val.jsonl", 8 if args.smoke else None))

    tokenizer = AutoTokenizer.from_pretrained(args.model, token=token)
    # One fixed "Today Date" in every prompt, the same one the Ollama Modelfile uses. The adapter and
    # the merged model save this template, so evaluation and export see the same prompt.
    if pin_chat_date(tokenizer, args.prompt_date) and rank == 0:
        print(f"chat template pinned to Today Date: {args.prompt_date}", flush=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {"token": token}
    bf16 = False
    if args.smoke:
        kwargs["dtype"] = torch.float32
    else:
        torch.cuda.set_device(local_rank)
        # bf16 where the GPU has it (L4, A10, A100 and newer); T4s fall back to fp16.
        bf16 = torch.cuda.is_bf16_supported()
        compute = torch.bfloat16 if bf16 else torch.float16
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute,
        )
        kwargs["dtype"] = compute
        # Each DDP process puts its whole quantized copy on its own GPU.
        kwargs["device_map"] = {"": local_rank}
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        target_modules=LORA_TARGETS,
        task_type="CAUSAL_LM",
    )
    bench = args.bench is not None
    max_steps = args.bench if bench else (3 if args.smoke else -1)
    config = SFTConfig(
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0 if args.smoke else 10,
        max_length=args.max_length,
        completion_only_loss=True,
        packing=False,
        fp16=not args.smoke and not bf16,
        bf16=bf16,
        gradient_checkpointing=not args.smoke,
        # Reentrant checkpointing and DDP do not mix with frozen base weights.
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # Every LoRA weight gets a gradient each step, so DDP need not search for unused ones.
        ddp_find_unused_parameters=False,
        optim="adamw_torch" if args.smoke else "paged_adamw_8bit",
        logging_steps=1 if args.smoke or bench else 10,
        eval_strategy="no" if bench else ("steps" if args.smoke else "epoch"),
        eval_steps=3 if args.smoke else None,
        save_strategy="no" if args.smoke or bench else "epoch",
        load_best_model_at_end=not (args.smoke or bench),
        metric_for_best_model="eval_loss",
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        use_cpu=args.smoke,
        dataloader_num_workers=2 if not args.smoke else 0,
    )

    class StepClock(TrainerCallback):
        """Wall-clock time of every optimizer step, for steady-state throughput."""

        def __init__(self) -> None:
            self.marks: list[float] = []

        def on_step_end(self, *_: Any, **__: Any) -> None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.marks.append(time.perf_counter())

    clock = StepClock()
    callbacks: list[Any] = [clock]
    reporter = ingest_reporter(rank)
    if reporter is not None:
        callbacks.append(reporter)
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=callbacks,
    )
    # Tokens the trainer actually sees (after the chat template), for tokens/sec.
    lengths = [len(x) for x in trainer.train_dataset["input_ids"]]
    tokens_per_epoch = sum(lengths)
    if reporter is not None:
        reporter.tokens_per_step = args.global_batch * tokens_per_epoch / max(len(lengths), 1)
    if rank == 0:
        print(
            f"world size {world}, per-GPU batch {args.batch_size}, accumulation {grad_accum}, "
            f"global batch {args.global_batch}, {'bf16' if bf16 else 'fp16' if not args.smoke else 'fp32'}, "
            f"{len(train_ds)} examples, {tokens_per_epoch:,} tokens per epoch",
            flush=True,
        )
    t0 = time.perf_counter()
    result = trainer.train()
    wall = time.perf_counter() - t0

    gpu = torch.cuda.get_device_name(local_rank) if torch.cuda.is_available() else "cpu"
    common = {
        "world_size": world,
        "gpu": gpu,
        "per_device_batch": args.batch_size,
        "grad_accum": grad_accum,
        "global_batch": args.global_batch,
        "precision": "bf16" if bf16 else ("fp16" if not args.smoke else "fp32"),
        "train_runtime_s": round(wall, 1),
    }
    if bench:
        skip = min(BENCH_SKIP, max(len(clock.marks) - 2, 0))
        span = clock.marks[-1] - clock.marks[skip] if len(clock.marks) > skip + 1 else float("nan")
        steps = len(clock.marks) - 1 - skip
        mean_tokens = tokens_per_epoch / max(len(lengths), 1)
        samples = steps * args.global_batch
        out = {
            **common,
            "timed_steps": steps,
            "seconds_per_step": round(span / max(steps, 1), 3),
            "samples_per_s": round(samples / span, 2),
            "tokens_per_s": round(samples * mean_tokens / span, 1),
            "tokens_per_s_per_gpu": round(samples * mean_tokens / span / world, 1),
        }
        if trainer.is_world_process_zero():
            (args.out / "bench.json").write_text(json.dumps(out, indent=2) + "\n")
            print(json.dumps(out, indent=2))
        return

    metrics = trainer.evaluate()
    if not trainer.is_world_process_zero():
        return
    adapter = args.out / "adapter"
    trainer.model.save_pretrained(str(adapter))
    tokenizer.save_pretrained(str(adapter))
    epochs_done = result.metrics.get("epoch", args.epochs)
    meta = {
        "base_model": args.model,
        "train_examples": len(train_ds),
        "eval_examples": len(eval_ds),
        "eval_loss": metrics.get("eval_loss"),
        "train_loss": result.metrics.get("train_loss"),
        "epochs": args.epochs,
        "lr": args.lr,
        "rank": args.rank,
        "smoke": args.smoke,
        **common,
        "tokens_per_s": round(tokens_per_epoch * epochs_done / wall, 1),
    }
    (args.out / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


def merge(args: argparse.Namespace) -> None:
    """Fold the adapter into full fp16 weights, the input llama.cpp's converter expects."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    meta = json.loads((args.out / "train_meta.json").read_text())
    token = os.environ.get("HF_TOKEN")
    base = AutoModelForCausalLM.from_pretrained(meta["base_model"], dtype=torch.float16, token=token)
    model = PeftModel.from_pretrained(base, str(args.out / "adapter")).merge_and_unload()
    merged = args.out / "merged"
    model.save_pretrained(str(merged), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(args.out / "adapter")).save_pretrained(str(merged))
    print(f"merged weights in {merged}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", nargs="?", default="train", choices=["train", "merge"])
    p.add_argument("--data", type=Path, default=Path("data/diagnosis/sft"))
    p.add_argument("--out", type=Path, default=Path("training/out"))
    p.add_argument("--model", default=os.environ.get("MODEL_ID", DEFAULT_MODEL))
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--global-batch", type=int, default=16, help="examples per optimizer step, across all GPUs")
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--prompt-date", default=PROMPT_DATE, help="the Today Date every prompt carries")
    p.add_argument("--smoke", action="store_true", help="a few CPU steps to test the code path")
    p.add_argument("--bench", type=int, default=None, metavar="STEPS", help="time this many steps, save nothing")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "merge":
        merge(args)
    else:
        train(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
