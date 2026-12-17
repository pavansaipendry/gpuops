"""Fine-tune, export and serve the gpuops diagnostician on Modal.

Everything here runs on your own Modal account, from your own terminal. Nothing
starts until you run one of these, and the two paid commands print a cost
estimate and ask before they spend anything.

    modal run training/modal_app.py::main                       # train on 4 x L4 (DDP), score, export GGUF
    modal run training/modal_app.py::main --gpus 2 --gpu A10    # another shape
    modal run training/modal_app.py::bench                      # scaling benchmark on 1, 2 and 4 GPUs
    modal deploy training/modal_app.py                    # the scale-to-zero Ollama endpoint

One-time setup, in your own terminal (never paste a token into a chat):

    pip install modal && modal setup
    modal secret create huggingface HF_TOKEN=<your token>   # after accepting the Llama 3.2 license

How training is laid out: one container with N GPUs of one type, and
`torchrun --standalone` starts one process per GPU. Each process holds its own
4-bit copy of the base model plus the LoRA weights and trains on its slice of
every batch; DDP averages the LoRA gradients across GPUs with NCCL all-reduce.
The global batch stays at 16 whatever N is, so every GPU count trains the same
model and only the wall-clock time and cost change. The held-out test windows
are then scored the same way, each GPU taking every Nth window. The GGUF export
runs afterwards on a CPU container, so the GPUs are not billed for it.

Cost control: each GPU function has a hard timeout (Modal stops the container
when it passes), and the estimate prints the most that timeout could cost
before you confirm. GPU prices below are from https://modal.com/pricing as of
December 2026; check them before a big run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
APP_NAME = "gpuops-train"
DEFAULT_MODEL = "meta-llama/Llama-3.2-3B-Instruct"

# $ per second, from modal.com/pricing (December 2026).
GPU_PRICE_PER_S = {
    "T4": 0.000150,
    "L4": 0.000206,
    "A10": 0.000275,
    "L40S": 0.000553,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
}
CPU_PRICE_PER_CORE_S = 0.0000131
MEM_PRICE_PER_GIB_S = 0.00000222

# Rough training throughput for QLoRA on a 3B model, tokens per second per GPU. These are
# guesses for the estimate only; `bench` measures the real figure for your account.
ROUGH_TOKENS_PER_S_PER_GPU = {"T4": 500, "L4": 1300, "A10": 1500, "L40S": 3000, "A100-40GB": 4000, "A100-80GB": 4000}
ROUGH_SCALING_EFFICIENCY = 0.85  # fraction of linear speedup DDP keeps; bench measures it
SETUP_MINUTES = 8  # container start, loading the base model on every GPU
AFTER_MINUTES = 10  # merge plus the sharded test-set eval

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("gpuops-train", create_if_missing=True)
VOL = Path("/vol")
REMOTE_REPO = Path("/root/gpuops")

train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "torch==2.16.0",
        "transformers==5.27.1",
        "trl==1.20.0",
        "peft==0.22.0",
        "datasets==5.2.0",
        "accelerate==1.16.0",
        "bitsandbytes>=0.45",
        "huggingface_hub>=0.30",
        "pydantic>=2.7",
        "httpx>=0.27",
    )
    .env({"PYTHONPATH": str(REMOTE_REPO / "src"), "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(REPO / "src", str(REMOTE_REPO / "src"), ignore=["**/__pycache__"])
    .add_local_dir(REPO / "training", str(REMOTE_REPO / "training"), ignore=["out", "results", "**/__pycache__"])
    .add_local_dir(
        REPO / "data" / "diagnosis",
        str(REMOTE_REPO / "data" / "diagnosis"),
        ignore=["runs.jsonl.gz", "**/runs.jsonl.gz", "sft", "teacher", "evals"],
    )
)

export_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/llama.cpp",
        "pip install -r /opt/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt",
    )
)

serve_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "ca-certificates", "zstd")
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
    .env({"OLLAMA_HOST": "0.0.0.0:11434", "OLLAMA_KEEP_ALIVE": "-1"})
    .add_local_file(REPO / "deploy" / "ollama" / "Modelfile", "/root/Modelfile")
)


def _sh(cmd: list[str], cwd: Path = REMOTE_REPO) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def _gpu_count() -> int:
    import torch

    return torch.cuda.device_count()


def _base_path(model: str) -> Path:
    return VOL / "models" / model.replace("/", "--")


# -- remote functions ---------------------------------------------------------------------


BASE_PATTERNS = ("*.json", "*.safetensors", "*.jinja", "tokenizer*")


@app.function(
    image=train_image,
    cpu=2,
    memory=4096,
    volumes={VOL: volume},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=1800,
)
def fetch_base(model: str = DEFAULT_MODEL) -> str:
    """Download the base model once into the volume, on a CPU container, so GPUs never wait on it.

    Goes file by file and prints each one, so a long download never looks like a hang in the logs.
    """
    from fnmatch import fnmatch

    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    dest = _base_path(model)
    marker = dest / ".download-complete"  # written last, so a cut-off download is never taken as done
    if marker.exists():
        print(f"base model already in the volume at {dest}", flush=True)
        return str(dest)
    try:
        token = os.environ["HF_TOKEN"]
        info = HfApi().model_info(model, token=token, files_metadata=True)
        files = [f for f in info.siblings if any(fnmatch(f.rfilename, pat) for pat in BASE_PATTERNS)]
        total = sum(f.size or 0 for f in files)
        print(f"downloading {model}: {len(files)} files, {total / 1e9:.1f} GB", flush=True)
        t0, done = time.time(), 0
        for i, f in enumerate(files, 1):
            hf_hub_download(model, f.rfilename, local_dir=dest, token=token)
            done += f.size or 0
            mins = (time.time() - t0) / 60
            gb = f"{done / 1e9:.1f} of {total / 1e9:.1f} GB"
            print(f"  [{i}/{len(files)}] {f.rfilename}: {gb}, {mins:.1f} min", flush=True)
    except GatedRepoError:
        # A plain RuntimeError, because the local side may not have huggingface_hub to unpickle
        # the original, and then all you'd see is "could not deserialize remote exception".
        raise RuntimeError(
            f"Hugging Face says your token can't download {model} yet. It is a gated model: open "
            f"its page on huggingface.co, accept the license and wait for the approval email, or "
            f"pass --model with an ungated copy of the same weights."
        ) from None
    except HfHubHTTPError as exc:
        raise RuntimeError(f"Hugging Face refused the download of {model}: {exc}") from None
    marker.write_text(model + "\n")
    volume.commit()
    print(f"base model saved to the volume in {(time.time() - t0) / 60:.1f} min", flush=True)
    return str(dest)


@app.function(
    image=train_image,
    gpu="L4:4",
    cpu=10,
    memory=65536,
    volumes={VOL: volume},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=90 * 60,
)
def train(sft: dict[str, bytes], run_name: str, model: str = DEFAULT_MODEL, epochs: float = 2.0) -> dict:
    """DDP QLoRA on every GPU in this container, merge, sharded eval. Results go to the volume."""
    t0 = time.time()
    n = _gpu_count()
    work = Path("/root/work")
    data = work / "sft"
    data.mkdir(parents=True, exist_ok=True)
    for name, blob in sft.items():
        (data / name).write_bytes(blob)
    out = work / "out"
    base = str(_base_path(model))
    torchrun = ["torchrun", "--standalone", f"--nproc_per_node={n}"]

    _sh(
        [*torchrun, "training/sft.py", "--data", str(data), "--out", str(out), "--model", base, "--epochs", f"{epochs}"]
    )
    t_train = time.time()
    _sh([sys.executable, "training/sft.py", "merge", "--out", str(out)])
    _sh([*torchrun, "training/eval_hf.py", "run", "--model", str(out / "merged"), "--out", str(out / "eval")])
    _sh([sys.executable, "training/eval_hf.py", "score", "--out", str(out / "eval")])

    dest = VOL / "runs" / run_name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for part in ("adapter", "merged", "eval"):
        shutil.copytree(out / part, dest / part)
    shutil.copy(out / "train_meta.json", dest / "train_meta.json")
    volume.commit()

    meta = json.loads((out / "train_meta.json").read_text())
    score = json.loads((out / "eval" / "score.json").read_text())
    return {
        "run": run_name,
        "gpus": n,
        "train": meta,
        "score": score,
        "minutes": {"train": round((t_train - t0) / 60, 1), "total": round((time.time() - t0) / 60, 1)},
    }


@app.function(
    image=train_image,
    gpu="L4:1",
    cpu=4,
    memory=32768,
    volumes={VOL: volume},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=30 * 60,
)
def bench_one(sft: dict[str, bytes], steps: int, model: str = DEFAULT_MODEL) -> dict:
    """Time `steps` optimizer steps on every GPU in this container. Saves nothing."""
    n = _gpu_count()
    work = Path(tempfile.mkdtemp())
    for name, blob in sft.items():
        (work / name).write_bytes(blob)
    out = work / "out"
    _sh(
        [
            "torchrun",
            "--standalone",
            f"--nproc_per_node={n}",
            "training/sft.py",
            "--data",
            str(work),
            "--out",
            str(out),
            "--model",
            str(_base_path(model)),
            "--bench",
            str(steps),
        ]
    )
    return json.loads((out / "bench.json").read_text())


EVAL_SETS = {"test": REMOTE_REPO / "data" / "diagnosis", "hard": REMOTE_REPO / "data" / "diagnosis" / "hard"}


@app.function(
    image=train_image,
    gpu="L4:4",
    cpu=10,
    memory=65536,
    volumes={VOL: volume},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=60 * 60,
)
def evaluate_run(run_name: str) -> dict:
    """Score the untuned base model on test and hard, and the fine-tune on hard, sharded across GPUs."""
    run = VOL / "runs" / run_name
    if not (run / "merged").exists():
        raise RuntimeError(f"no fine-tuned model at runs/{run_name} in the volume; check the run name")
    base = json.loads((run / "train_meta.json").read_text())["base_model"]
    n = _gpu_count()
    torchrun = ["torchrun", "--standalone", f"--nproc_per_node={n}"]
    jobs = [("base", base, "test"), ("base", base, "hard"), ("finetuned", str(run / "merged"), "hard")]
    scores: dict[str, dict] = {}
    for who, model_dir, split in jobs:
        out = run / "evals" / f"{who}-{split}"
        if out.exists():
            shutil.rmtree(out)
        common = ["--data", str(EVAL_SETS[split]), "--split", split, "--out", str(out)]
        t0 = time.time()
        _sh([*torchrun, "training/eval_hf.py", "run", "--model", model_dir, *common])
        _sh([sys.executable, "training/eval_hf.py", "score", *common])
        scores[f"{who}-{split}"] = {
            **json.loads((out / "score.json").read_text()),
            "minutes": round((time.time() - t0) / 60, 1),
        }
        volume.commit()
    return {"run": run_name, "base_model": base, "gpus": n, "scores": scores}


@app.function(image=export_image, cpu=4, memory=24576, volumes={VOL: volume}, timeout=30 * 60)
def export(run_name: str, quant: str = "q8_0") -> str:
    """Convert the merged weights to GGUF on a CPU container and mark it as the one to serve."""
    run = VOL / "runs" / run_name
    gguf = run / f"gpuops-diagnose-{quant}.gguf"
    _sh(
        [
            sys.executable,
            "/opt/llama.cpp/convert_hf_to_gguf.py",
            str(run / "merged"),
            "--outtype",
            quant,
            "--outfile",
            str(gguf),
        ],
        cwd=Path("/opt/llama.cpp"),
    )
    latest = VOL / "latest"
    latest.mkdir(exist_ok=True)
    shutil.copy(gguf, latest / "gpuops-diagnose.gguf")
    (latest / "run.txt").write_text(run_name + "\n")
    volume.commit()
    return str(gguf.relative_to(VOL))


@app.function(
    image=serve_image,
    gpu="T4",
    volumes={VOL: volume},
    scaledown_window=300,  # stop 5 minutes after the last request; nothing is billed while stopped
    max_containers=1,
    timeout=60 * 60,
)
@modal.web_server(11434, startup_timeout=600, requires_proxy_auth=True)
def serve() -> None:
    """Ollama with the latest exported model, as `gpuops-diagnose`. Callers need a Modal proxy token."""
    import urllib.request

    subprocess.Popen(["ollama", "serve"])
    for _ in range(120):
        try:
            urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2)
            break
        except OSError:
            time.sleep(1)
    modelfile = Path("/root/Modelfile").read_text()
    lines = [
        "FROM /vol/latest/gpuops-diagnose.gguf" if line.startswith("FROM ") else line for line in modelfile.splitlines()
    ]
    Path("/tmp/Modelfile").write_text("\n".join(lines) + "\n")
    subprocess.run(["ollama", "create", "gpuops-diagnose", "-f", "/tmp/Modelfile"], check=True)


# -- local side: estimates, confirmation, and the commands you run --------------------------


def _build_sft() -> dict[str, bytes]:
    """Build the SFT split locally from the committed windows (and teacher rationales, if present)."""
    sys.path.insert(0, str(REPO / "src"))
    from gpuops.diagnose import dataset

    tmp = Path(tempfile.mkdtemp())
    shutil.copy(REPO / "data" / "diagnosis" / "windows.jsonl.gz", tmp / "windows.jsonl.gz")
    rationales = REPO / "data" / "diagnosis" / "teacher" / "rationales.jsonl"
    counts = dataset.sft(tmp, rationales if rationales.exists() else None)
    print(f"training data: {counts}; teacher rationales: {'yes' if rationales.exists() else 'no, template text'}")
    return {p.name: p.read_bytes() for p in sorted((tmp / "sft").glob("*.jsonl"))}


def _rate_per_s(gpu: str, gpus: int, cpu: float, mem_gib: float) -> float:
    if gpu not in GPU_PRICE_PER_S:
        raise SystemExit(f"unknown GPU type {gpu}; pick one of {', '.join(GPU_PRICE_PER_S)}")
    return gpus * GPU_PRICE_PER_S[gpu] + cpu * CPU_PRICE_PER_CORE_S + mem_gib * MEM_PRICE_PER_GIB_S


def _resources(gpus: int) -> tuple[float, int]:
    """CPU cores and memory (MiB) for a container with this many GPUs."""
    return 2.0 + 2.0 * gpus, 16384 * gpus


def _confirm(yes: bool, command: str) -> bool:
    """Without --yes, show the estimate and stop. Nothing has been billed at this point.

    This used to ask y/N, but `modal run` draws its progress spinner over the prompt, so the
    question never showed and the run sat waiting for an answer nobody knew was asked.
    """
    if yes:
        return True
    print("\nNothing started and nothing billed. To start it, run the same command with --yes added:")
    print(f"  modal run {command} --yes")
    return False


@app.local_entrypoint()
def main(
    gpus: int = 4,
    gpu: str = "L4",
    epochs: float = 2.0,
    timeout_min: int = 0,
    model: str = DEFAULT_MODEL,
    run_name: str = "",
    yes: bool = False,
) -> None:
    sft = _build_sft()
    chars = sum(len(b) for name, b in sft.items() if name == "train.jsonl")
    tokens = chars / 3.0 * epochs
    cpu, mem = _resources(gpus)
    rate = _rate_per_s(gpu, gpus, cpu, mem / 1024)
    train_min = tokens / (ROUGH_TOKENS_PER_S_PER_GPU[gpu] * gpus * (ROUGH_SCALING_EFFICIENCY if gpus > 1 else 1)) / 60
    expected_min = SETUP_MINUTES + train_min + AFTER_MINUTES
    # Default hard timeout: twice the rough estimate, between 45 minutes and 4 hours.
    timeout_min = timeout_min or int(min(max(2 * expected_min, 45), 240))
    export_worst = 30 * 60 * (4 * CPU_PRICE_PER_CORE_S + 24 * MEM_PRICE_PER_GIB_S)
    run_name = run_name or time.strftime("%Y%m%d-%H%M%S") + f"-{gpus}x{gpu}"

    print(f"\nrun {run_name}: {gpus} x {gpu}, {cpu:g} CPU cores, {mem // 1024} GiB, DDP with torchrun")
    print(f"about {tokens / 1e6:.1f}M training tokens ({epochs:g} epochs), global batch 16")
    print(f"rate while running: ${rate * 3600:.2f}/hour")
    print(f"rough estimate: {expected_min:.0f} minutes, about ${rate * expected_min * 60:.2f}")
    print(
        f"most it can cost: ${rate * timeout_min * 60 + export_worst:.2f} "
        f"(hard timeout of {timeout_min} minutes, plus at most ${export_worst:.2f} for the CPU export)"
    )
    if not _confirm(yes, "training/modal_app.py::main"):
        return

    print("\nstep 1: base model into the Modal volume (a CPU container; about 6 GB, first run only)", flush=True)
    print(fetch_base.remote(model))
    cores, mib = _resources(gpus)
    print(f"step 2: training on {gpus} x {gpu}; follow it with `modal app logs {app.app_id} -f`", flush=True)
    result = train.with_options(gpu=f"{gpu}:{gpus}", cpu=cores, memory=mib, timeout=timeout_min * 60).remote(
        sft, run_name, model, epochs
    )
    print("step 3: exporting GGUF on a CPU container", flush=True)
    gguf = export.remote(run_name)
    results = REPO / "training" / "results"
    results.mkdir(exist_ok=True)
    (results / f"{run_name}.json").write_text(json.dumps(result, indent=2) + "\n")
    s = result["score"]
    print(
        f"\ndone in {result['minutes']['total']} minutes ({result['minutes']['train']} training). "
        f"test accuracy {s['accuracy']}, macro-F1 {s['macro_f1']}, valid JSON {s['valid']}"
    )
    print(f"saved training/results/{run_name}.json")
    print(f"\nGet the model:   modal volume get gpuops-train {gguf} deploy/ollama/gpuops-diagnose-q8_0.gguf")
    print("Or serve it on Modal: modal deploy training/modal_app.py")


@app.local_entrypoint()
def bench(counts: str = "1,2,4", gpu: str = "L4", steps: int = 40, model: str = DEFAULT_MODEL, yes: bool = False):
    """Measure how training speed scales with GPU count. Same model, same global batch, fixed steps."""
    ns = [int(x) for x in counts.split(",")]
    sft = _build_sft()
    total, worst = 0.0, 0.0
    for n in ns:
        cpu, mem = _resources(n)
        rate = _rate_per_s(gpu, n, cpu, mem / 1024)
        total += rate * 12 * 60  # roughly: start, load the model, time the steps
        worst += rate * 30 * 60
    print(f"\nscaling bench on {gpu}: {ns} GPUs, {steps} steps each, run side by side")
    print(f"rough estimate: about ${total:.2f}; most it can cost: ${worst:.2f} (30-minute timeout each)")
    if not _confirm(yes, "training/modal_app.py::bench"):
        return

    print("\nstep 1: base model into the Modal volume (a CPU container; about 6 GB, first run only)", flush=True)
    print(fetch_base.remote(model))
    print(f"step 2: {len(ns)} GPU containers at once; logs: `modal app logs {app.app_id} -f`", flush=True)
    calls = []
    for n in ns:
        cpu, mem = _resources(n)
        calls.append(bench_one.with_options(gpu=f"{gpu}:{n}", cpu=cpu, memory=mem).spawn(sft, steps, model))
    rows = [c.get() for c in calls]
    base = rows[0]["samples_per_s"] / ns[0]
    lines = ["| GPUs | Samples/s | Tokens/s | Speedup | Scaling efficiency |", "|---|---|---|---|---|"]
    for n, r in zip(ns, rows, strict=True):
        speedup = r["samples_per_s"] / (base * ns[0]) if base else float("nan")
        lines.append(
            f"| {n} x {gpu} | {r['samples_per_s']} | {r['tokens_per_s']:,.0f} | {speedup:.2f}x | "
            f"{speedup / (n / ns[0]):.0%} |"
        )
    table = "\n".join(lines)
    results = REPO / "training" / "results"
    results.mkdir(exist_ok=True)
    (results / "scaling.json").write_text(json.dumps({"gpu": gpu, "steps": steps, "runs": rows}, indent=2) + "\n")
    (results / "scaling.md").write_text(table + "\n")
    print("\n" + table)
    print("\nsaved training/results/scaling.json and scaling.md")


@app.local_entrypoint()
def evaluate(run_name: str, gpus: int = 4, gpu: str = "L4", timeout_min: int = 60, yes: bool = False):
    """Baselines for a finished run: the base model before fine-tuning, and both models on the hard set."""
    cpu, mem = _resources(gpus)
    rate = _rate_per_s(gpu, gpus, cpu, mem / 1024)
    expected_min = 25  # three passes over 197 + 715 + 715 windows; the base model writes longer answers
    print(f"\nevaluate {run_name}: base model on test and hard, fine-tune on hard, {gpus} x {gpu}")
    print(f"rough estimate: {expected_min} minutes, about ${rate * expected_min * 60:.2f}")
    print(f"most it can cost: ${rate * timeout_min * 60:.2f} (hard timeout of {timeout_min} minutes)")
    if not _confirm(yes, f"training/modal_app.py::evaluate --run-name {run_name}"):
        return
    print(f"logs: `modal app logs {app.app_id} -f`", flush=True)
    result = evaluate_run.with_options(gpu=f"{gpu}:{gpus}", cpu=cpu, memory=mem, timeout=timeout_min * 60).remote(
        run_name
    )
    results = REPO / "training" / "results"
    results.mkdir(exist_ok=True)
    path = results / f"{run_name}.baselines.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    lines = ["| Model | Set | Accuracy | Macro-F1 | Valid JSON | Onset | Grounded |", "|---|---|---|---|---|---|---|"]
    for key, s in result["scores"].items():
        who, split = key.split("-")
        lines.append(
            f"| {who} | {split} | {s['accuracy']} | {s['macro_f1']} | {s['valid']} | {s['onset']} | {s['grounded']} |"
        )
    print("\n" + "\n".join(lines))
    print(f"\nsaved {path.relative_to(REPO)}")
