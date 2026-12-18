"""Score a Hugging Face model on held-out windows (test, or the hard set), sharded across GPUs.

    torchrun --standalone --nproc_per_node=4 training/eval_hf.py run --model training/out/merged --out training/out/eval
    python training/eval_hf.py score --out training/out/eval

Each process takes every Nth test window (rank r takes rows r, r+N, ...),
generates greedily in batches with left padding, and writes its own
preds.rank<r>.jsonl. `score` joins the shards and scores them with the same
scorer the repo uses for every other backend, so the numbers line up with the
rules and Ollama rows in the README. This scores the fp16 weights; score the
GGUF again through Ollama after export, since quantization can cost accuracy.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gpuops.diagnose import evals  # noqa: E402
from gpuops.diagnose.chat_date import PROMPT_DATE, pin_chat_date  # noqa: E402
from gpuops.diagnose.schema import Diagnosis, DiagnosisInput  # noqa: E402
from gpuops.diagnose.window import SYSTEM_PROMPT, render  # noqa: E402

FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def parse(text: str) -> Diagnosis:
    """The model's answer as a Diagnosis. Forgives a Markdown fence or words around the object.

    Ollama constrains decoding to the schema, and plain `generate` doesn't, so an untuned base
    model would otherwise lose on wrapping alone. Every model here is parsed the same way.
    """
    text = FENCE.sub("", text.strip())
    try:
        return Diagnosis.model_validate_json(text)
    except Exception:  # noqa: BLE001 - try the outermost braces before giving up
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return Diagnosis.model_validate_json(text[start : end + 1])


def run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "cpu":
        dtype = torch.float32

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"  # generation continues from the right edge
    pin_chat_date(tok, args.prompt_date)  # the date training and Ollama use, not today's
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    rows = evals.test_rows(args.data, args.split, args.limit)[rank::world]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"preds.rank{rank}.jsonl").open("w") as fh:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            prompts = [
                tok.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": render(DiagnosisInput.model_validate(r["input"]))},
                    ],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                for r in batch
            ]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(
                    **enc, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id
                )
            per_row_ms = (time.perf_counter() - t0) * 1000 / len(batch)
            for r, seq in zip(batch, out[:, enc["input_ids"].shape[1] :], strict=True):
                text = tok.decode(seq, skip_special_tokens=True)
                pred = {"id": r["id"], "latency_ms": round(per_row_ms, 1)}
                try:
                    pred.update(ok=True, diagnosis=parse(text).model_dump())
                except Exception as exc:  # noqa: BLE001 - any parse failure is a scored miss
                    pred.update(ok=False, error=str(exc)[:200])
                fh.write(json.dumps(pred) + "\n")
    print(f"rank {rank}: {len(rows)} windows scored", flush=True)


def score(args: argparse.Namespace) -> dict:
    preds = []
    for shard in sorted(args.out.glob("preds.rank*.jsonl")):
        preds += [json.loads(line) for line in shard.read_text().splitlines() if line.strip()]
    ids = {p["id"] for p in preds}
    rows = [r for r in evals.test_rows(args.data, args.split, args.limit) if r["id"] in ids]
    result = evals.score(rows, preds)
    (args.out / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "per_class"}, indent=2))
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "score"])
    p.add_argument("--model", type=Path, default=Path("training/out/merged"))
    p.add_argument("--data", type=Path, default=Path("data/diagnosis"))
    p.add_argument("--out", type=Path, default=Path("training/out/eval"))
    p.add_argument("--split", default="test", help="test, or hard with --data data/diagnosis/hard")
    p.add_argument("--limit", type=int, default=None, help="an evenly spaced sample of N windows")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--prompt-date", default=PROMPT_DATE, help="the Today Date every prompt carries")
    args = p.parse_args(argv)
    if args.cmd == "run":
        run(args)
    else:
        score(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
