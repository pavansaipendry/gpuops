"""QLoRA fine-tune of a small instruct model into the gpuops diagnostician.

Made for one free Kaggle T4 (16 GB, fp16 only), and runs anywhere with a CUDA GPU:

    python training/sft.py --data data/diagnosis/sft --out training/out

Then merge the adapter into the base weights so llama.cpp can convert it:

    python training/sft.py merge --out training/out

The base model defaults to Llama 3.2 3B Instruct. It is gated on Hugging Face:
accept its license on the model page with your own account, and make your
token available as HF_TOKEN (on Kaggle, as a notebook secret). Any chat model
with a chat template works; pass --model.

Training data is the chat-format SFT split from `gpuops.diagnose.dataset sft`.
Each example becomes a prompt (system + window) and a completion (the JSON
diagnosis), and the loss is taken on the completion only, so the model learns
to answer, not to repeat the window back.

--smoke runs a few steps on the CPU with no quantization, to check the code
path without a GPU. It says nothing about quality.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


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


def train(args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    token = os.environ.get("HF_TOKEN")
    limit = 16 if args.smoke else None
    train_ds = Dataset.from_list(load_split(args.data / "train.jsonl", limit))
    eval_ds = Dataset.from_list(load_split(args.data / "val.jsonl", 8 if args.smoke else None))

    tokenizer = AutoTokenizer.from_pretrained(args.model, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {"token": token}
    if args.smoke:
        kwargs["dtype"] = torch.float32
    else:
        # T4s have no bf16: 4-bit weights, fp16 compute.
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        kwargs["dtype"] = torch.float16
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        target_modules=LORA_TARGETS,
        task_type="CAUSAL_LM",
    )
    config = SFTConfig(
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=3 if args.smoke else -1,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0 if args.smoke else 10,
        max_length=args.max_length,
        completion_only_loss=True,
        packing=False,
        fp16=not args.smoke,
        bf16=False,
        gradient_checkpointing=not args.smoke,
        optim="adamw_torch" if args.smoke else "paged_adamw_8bit",
        logging_steps=1 if args.smoke else 10,
        eval_strategy="steps" if args.smoke else "epoch",
        eval_steps=3 if args.smoke else None,
        save_strategy="no" if args.smoke else "epoch",
        load_best_model_at_end=not args.smoke,
        metric_for_best_model="eval_loss",
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        use_cpu=args.smoke,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    metrics = trainer.evaluate()
    adapter = args.out / "adapter"
    trainer.model.save_pretrained(str(adapter))
    tokenizer.save_pretrained(str(adapter))
    meta = {
        "base_model": args.model,
        "train_examples": len(train_ds),
        "eval_examples": len(eval_ds),
        "eval_loss": metrics.get("eval_loss"),
        "epochs": args.epochs,
        "lr": args.lr,
        "rank": args.rank,
        "smoke": args.smoke,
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
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--smoke", action="store_true", help="a few CPU steps to test the code path")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "merge":
        merge(args)
    else:
        train(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
