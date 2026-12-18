"""The diagnoser retrain, as one gpuops job on Modal.

gpuops starts this through its Modal backend when someone calls the
`retrain_diagnoser` tool (see training/retrain_via_gpuops.py). It runs inside
the `run_job` container from training/modal_app.py, with the repo at
/root/gpuops and the `gpuops-train` volume at /vol, on as many GPUs as the
resource class gave it:

1. the base model into the volume, the first time only
2. the SFT split from the committed windows (plus teacher rationales, if they
   were uploaded to /vol/data/teacher/rationales.jsonl)
3. QLoRA with torchrun across every GPU, reporting loss, grad norm, lr and
   throughput to gpuops as it goes
4. merge, then the held-out test windows scored on every GPU, with the scores
   sent to gpuops as the run's last metrics
5. everything saved under /vol/runs/<run_id>, and a q8_0 GGUF for Ollama

The last line it prints is `GPUOPS_RESULT {json}`. It never replaces
/vol/latest, the model the Modal Ollama endpoint serves: promote a retrain
with `modal run training/modal_app.py::export --run-name <run_id>` once you
like its scores.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from gpuops.job.client import IngestClient  # noqa: E402

BASE_PATTERNS = ("*.json", "*.safetensors", "*.jinja", "tokenizer*")
CONVERTER_PYTHON = Path("/opt/convert/bin/python")
CONVERTER = Path("/opt/llama.cpp/convert_hf_to_gguf.py")
GLOBAL_BATCH = 16  # sft.py's default; kept fixed whatever the GPU count
SCORE_KEYS = ("accuracy", "macro_f1", "valid", "onset", "grounded")


def stage(text: str) -> None:
    print(f"\n== {text}", flush=True)


def sh(cmd: list[str], *, env: dict[str, str] | None = None, cwd: Path = REPO) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def base_dir(vol: Path, model: str) -> Path:
    return vol / "models" / model.replace("/", "--")


def ensure_base(vol: Path, model: str) -> Path:
    """The base model in the volume. Downloads it file by file the first time, then never again."""
    dest = base_dir(vol, model)
    marker = dest / ".download-complete"  # written last, so a cut-off download is never taken as done
    if marker.exists():
        print(f"base model already in the volume at {dest}", flush=True)
        return dest
    from fnmatch import fnmatch

    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    token = os.environ.get("HF_TOKEN")
    try:
        # A gated repo can answer model_info and still refuse the files, so both calls sit in here.
        info = HfApi().model_info(model, token=token, files_metadata=True)
        files = [f for f in info.siblings if any(fnmatch(f.rfilename, pat) for pat in BASE_PATTERNS)]
        total = sum(f.size or 0 for f in files)
        print(f"downloading {model}: {len(files)} files, {total / 1e9:.1f} GB", flush=True)
        for i, f in enumerate(files, 1):
            hf_hub_download(model, f.rfilename, local_dir=dest, token=token)
            print(f"  [{i}/{len(files)}] {f.rfilename}", flush=True)
    except GatedRepoError:
        raise SystemExit(
            f"Hugging Face says this token can't download {model}, a gated model. Use the ungated "
            f"unsloth/Llama-3.2-3B-Instruct (the default), or accept {model}'s license on huggingface.co"
        ) from None
    marker.write_text(model + "\n")
    return dest


def build_sft(work: Path, vol: Path) -> dict[str, int]:
    from gpuops.diagnose import dataset

    work.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "data" / "diagnosis" / "windows.jsonl.gz", work / "windows.jsonl.gz")
    rationales = vol / "data" / "teacher" / "rationales.jsonl"
    counts = dataset.sft(work, rationales if rationales.exists() else None)
    print(f"teacher rationales: {'yes' if rationales.exists() else 'no, template text'}", flush=True)
    return counts


def last_step(out: Path, train_examples: int, epochs: float) -> int:
    """The trainer's final optimizer step, from its saved state; computed if no state was kept."""
    steps = []
    for state in out.glob("checkpoints/checkpoint-*/trainer_state.json"):
        try:
            steps.append(int(json.loads(state.read_text())["global_step"]))
        except (OSError, ValueError, KeyError):
            continue
    return max(steps) if steps else math.ceil(train_examples / GLOBAL_BATCH * epochs)


def score_metrics(score: dict[str, Any]) -> dict[str, float]:
    return {f"test_{k}": float(score[k]) for k in SCORE_KEYS if isinstance(score.get(k), (int, float))}


def export_gguf(merged: Path, dest: Path, quant: str = "q8_0") -> Path | None:
    """llama.cpp's converter, from its own virtualenv in the job image. None if it failed."""
    gguf = dest / f"gpuops-diagnose-{quant}.gguf"
    if not (CONVERTER_PYTHON.exists() and CONVERTER.exists()):
        print("no llama.cpp converter in this image; skipping the GGUF export", flush=True)
        return None
    try:
        sh(
            [str(CONVERTER_PYTHON), str(CONVERTER), str(merged), "--outtype", quant, "--outfile", str(gguf)],
            cwd=CONVERTER.parent,
        )
    except subprocess.CalledProcessError as exc:
        print(f"GGUF export failed ({exc}); the trained model is still saved", flush=True)
        return None
    return gguf


def gpu_count() -> int:
    import torch

    return torch.cuda.device_count()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-id", required=True)
    p.add_argument("--ingest-url", default=None)
    p.add_argument("--model", default="unsloth/Llama-3.2-3B-Instruct")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--no-export", action="store_true")
    p.add_argument("--vol", type=Path, default=Path("/vol"))
    p.add_argument("--work", type=Path, default=Path("/root/work"))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    t0 = time.time()
    n = gpu_count()
    if n < 1:
        raise SystemExit("this retrain needs at least one GPU; pick a GPU resource class such as modal-l4x4")

    stage("1/5 base model")
    base = ensure_base(args.vol, args.model)

    stage("2/5 training data")
    counts = build_sft(args.work, args.vol)

    stage(f"3/5 QLoRA on {n} GPU{'s' if n > 1 else ''}")
    out = args.work / "out"
    env = dict(os.environ)
    if args.ingest_url:
        env |= {"GPUOPS_RUN_ID": args.run_id, "GPUOPS_INGEST_URL": args.ingest_url}
    torchrun = ["torchrun", "--standalone", f"--nproc_per_node={n}"]
    sh(
        [
            *torchrun,
            "training/sft.py",
            "--data",
            str(args.work / "sft"),
            "--out",
            str(out),
            "--model",
            str(base),
            "--epochs",
            f"{args.epochs:g}",
            "--lr",
            f"{args.lr:g}",
            "--rank",
            str(args.rank),
        ],
        env=env,
    )
    t_train = time.time()

    stage("4/5 merge and score the held-out test windows")
    sh([sys.executable, "training/sft.py", "merge", "--out", str(out)])
    sh([*torchrun, "training/eval_hf.py", "run", "--model", str(out / "merged"), "--out", str(out / "eval")])
    sh([sys.executable, "training/eval_hf.py", "score", "--out", str(out / "eval")])
    meta = json.loads((out / "train_meta.json").read_text())
    score = json.loads((out / "eval" / "score.json").read_text())
    step = last_step(out, int(meta.get("train_examples") or counts.get("train", 0)), args.epochs)
    if args.ingest_url:
        client = IngestClient(args.ingest_url, args.run_id, os.environ.get("GPUOPS_INGEST_TOKEN", ""))
        client.metric(step, score_metrics(score))
        client.close()

    stage("5/5 save to the volume")
    dest = args.vol / "runs" / args.run_id
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for part in ("adapter", "merged", "eval"):
        shutil.copytree(out / part, dest / part)
    shutil.copy(out / "train_meta.json", dest / "train_meta.json")
    gguf = None if args.no_export else export_gguf(dest / "merged", dest)

    result = {
        "run": args.run_id,
        "gpus": n,
        "data": counts,
        "train": meta,
        "score": {k: v for k, v in score.items() if k != "per_class"},
        "saved": str(dest),
        "gguf": str(gguf) if gguf else None,
        "minutes": {"train": round((t_train - t0) / 60, 1), "total": round((time.time() - t0) / 60, 1)},
    }
    print(
        f"\ntest accuracy {score.get('accuracy')}, macro-F1 {score.get('macro_f1')}, valid JSON {score.get('valid')}",
        flush=True,
    )
    if gguf is None and not args.no_export:
        print(f"export it later with: modal run training/modal_app.py::export --run-name {args.run_id}", flush=True)
    print("GPUOPS_RESULT " + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
