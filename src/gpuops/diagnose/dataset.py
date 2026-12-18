"""Labelled diagnosis data from fault-injected training runs.

    python -m gpuops.diagnose.dataset generate --out data/diagnosis     # runs the jobs (CPU, free)
    python -m gpuops.diagnose.dataset windows  --out data/diagnosis     # cuts runs into labelled windows
    python -m gpuops.diagnose.dataset sft      --out data/diagnosis [--rationales rationales.jsonl]
    python -m gpuops.diagnose.dataset generate --hard --seed 23 --out data/diagnosis/hard   # held-out, never trained on
    python -m gpuops.diagnose.dataset windows  --hard --out data/diagnosis/hard

`generate` launches the built-in training job as plain subprocesses with a
sampled config and an injected fault, and keeps everything it printed. Each
run is then cut at several points into windows, the way an agent polling the
run would have seen it. A window's label is the injected fault if the fault is
visible by then (its step has passed, or its log line has appeared), and
`healthy` otherwise. Splits are by run, stratified by fault kind, so no run
leaks across train, val and test.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .schema import FAULT_TO_CLASS, Diagnosis, DiagnosisInput
from .targets import grounded, template
from .window import JUMP_FACTOR, JUMP_HISTORY, SYSTEM_PROMPT, build_input, render

GENERATOR_VERSION = 2
STEP_RE = re.compile(r"^step (\d+) loss (\S+) grad_norm (\S+) lr (\S+) step_time ([\d.]+|nan|inf)ms$")
MARKERS = {
    "stall": "waiting for shard",
    "oom": "out of memory",
    "preemption": "received termination notice",
}
# Runs per fault kind. The three faults that only show in the numbers get the most runs;
# OOM and preemption runs end at the fault, so they give fewer windows each.
ALLOCATION = {None: 55, "lr_spike": 50, "bad_shard": 50, "stall": 50, "nan": 25, "oom": 35, "preemption": 35}

# Version 2 hides the easy tells. The first version scored 100% with plain rules because every fault
# left a marker: the learning rate column jumped, a stalled loader printed "waiting for shard". Here:
# - the learning rate is not observed at all (many training loops never log it), so a spike only
#   shows as what it does to the loss and gradient norm;
# - stalls are quiet, and every run, healthy or not, has slow steps of its own: a sync before each
#   checkpoint (up to 1.5 s) and the odd random hiccup (up to 0.6 s);
# - every run sees the odd messy batch, a single step where part of the batch is garbage, so lone
#   loss blips are normal and only a run of bad steps is a bad shard.
# What still separates the classes is the shape: a stall is a slow step that is not a checkpoint, or
# several slow steps in a row; a bad shard is a burst of high loss that comes back down; an LR spike
# lifts the loss and keeps it noisy, and shifts the gradient norm. OOM, preemption and NaN keep their
# honest signals (an exit code, an error, a non-finite loss), because that is what they look like.


def _noise(rng: random.Random, hard: bool = False) -> dict[str, float]:
    if hard:
        return {
            "ckpt_pause_s": round(rng.uniform(1.0, 2.0), 2),
            "hiccup_prob": round(rng.uniform(0.02, 0.04), 3),
            "hiccup_max_s": round(rng.uniform(0.4, 0.7), 2),
            "hard_batch_prob": round(rng.uniform(0.04, 0.07), 3),
            "hard_batch_frac": round(rng.uniform(0.25, 0.4), 2),
        }
    return {
        "ckpt_pause_s": round(rng.uniform(0.3, 1.5), 2),
        "hiccup_prob": round(rng.uniform(0.01, 0.05), 3),
        "hiccup_max_s": round(rng.uniform(0.2, 0.6), 2),
        "hard_batch_prob": round(rng.uniform(0.0, 0.04), 3),
        "hard_batch_frac": round(rng.uniform(0.1, 0.35), 2),
    }


def _stall_start(rng: random.Random, lo: int, hi: int, steps: int, every: int) -> int:
    """A start step whose stall does not overlap a checkpoint step, so it can't pass for a checkpoint sync."""
    for _ in range(1000):
        at = rng.randint(lo, hi)
        if all(s % every for s in range(at, at + steps)):
            return at
    raise ValueError("no stall start clear of checkpoints")


def sample_spec(rng: random.Random, kind: str | None, index: int) -> dict[str, Any]:
    max_steps = rng.choice([150, 200, 250])
    lr = round(10 ** rng.uniform(-3, math.log10(8e-3)), 6)
    config = {
        "max_steps": max_steps,
        "lr": lr,
        "batch_size": rng.choice([8, 16, 32]),
        "block_size": rng.choice([32, 64]),
        "n_layer": rng.choice([1, 2, 3]),
        "n_head": 2,
        "n_embd": rng.choice([32, 64]),
        "grad_clip": 1.0 if rng.random() < 0.3 else None,
        "weight_decay": rng.choice([0.0, 0.0, 0.01]),
        "seed": rng.randrange(1, 10_000),
        "checkpoint_every": rng.choice([25, 50]),
        "log_every": 1,
        "corpus_chars": 50_000,
        **_noise(rng),
    }
    fault = None
    if kind is not None:
        fault = {"kind": kind, "at_step": rng.randint(40, max_steps - 30)}
        if kind == "lr_spike":
            # The learning rate lands somewhere between 0.02 and 0.3, at least 3x the configured one.
            target = 10 ** rng.uniform(math.log10(2e-2), math.log10(0.3))
            fault["factor"] = round(max(3.0, target / lr), 1)
        elif kind == "stall":
            steps = 1 if rng.random() < 0.6 else rng.randint(2, 5)
            fault.update(
                stall_steps=steps,
                seconds=round(rng.uniform(0.8, 5.0) if steps == 1 else rng.uniform(0.35, 1.5), 2),
                quiet=True,
                at_step=_stall_start(rng, 40, max_steps - 30, steps, config["checkpoint_every"]),
            )
        elif kind == "bad_shard":
            fault["duration_steps"] = int(10 ** rng.uniform(math.log10(3), math.log10(30.99)))
            fault["fraction"] = round(rng.uniform(0.6, 1.0), 2)
    return {"run_id": f"ds-{kind or 'healthy'}-{index:03d}", "config": config, "fault": fault, "hide_lr": True}


def sample_specs(seed: int, scale: float = 1.0) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    specs = []
    for kind, n in ALLOCATION.items():
        for i in range(max(1, round(n * scale))):
            specs.append(sample_spec(rng, kind, i))
    return specs


# The hard held-out set: never trained on, built to test whether the model learned the failure
# patterns or only the ranges it was shown. Everything about it sits outside the training
# distribution: a deeper model with a different width, context, batch and run length; more noise
# (longer checkpoint syncs, more hiccups and messy batches); faults outside the training ranges
# (LR spikes that land either lower or far higher than in training, 2-step bad shards that
# corrupt under 60% of each batch, single stalls shorter than any in training and long runs of
# mildly slow steps); and healthy runs pushed to a higher learning rate with no clipping.
HARD_ALLOCATION = {None: 24, "lr_spike": 24, "bad_shard": 20, "stall": 12, "nan": 6, "oom": 6, "preemption": 6}


def sample_hard_spec(rng: random.Random, kind: str | None, index: int) -> dict[str, Any]:
    max_steps = 300
    noisy = kind is None and index % 2 == 1
    lr = (
        round(10 ** rng.uniform(math.log10(4e-3), math.log10(1.2e-2)), 6)
        if noisy
        else round(10 ** rng.uniform(math.log10(5e-4), math.log10(4e-3)), 6)
    )
    config = {
        "max_steps": max_steps,
        "lr": lr,
        "batch_size": 24,
        "block_size": 48,
        "n_layer": 4,
        "n_head": 2,
        "n_embd": 48,
        "grad_clip": None,
        "weight_decay": 0.0,
        "seed": rng.randrange(10_000, 20_000),
        "checkpoint_every": 40,
        "log_every": 1,
        "corpus_chars": 50_000,
        **_noise(rng, hard=True),
    }
    fault = None
    if kind is not None:
        fault = {"kind": kind, "at_step": rng.randint(60, max_steps - 40)}
        if kind == "lr_spike":
            low = index % 2 == 0
            target = 10 ** (
                rng.uniform(math.log10(1.2e-2), math.log10(2e-2))
                if low
                else rng.uniform(math.log10(0.35), math.log10(0.7))
            )
            fault["factor"] = round(max(3.0, target / lr), 1)
        elif kind == "stall":
            steps = 1 if index % 2 == 0 else rng.randint(6, 8)
            fault.update(
                stall_steps=steps,
                seconds=round(rng.uniform(0.6, 0.8) if steps == 1 else rng.uniform(0.25, 0.35), 2),
                quiet=True,
                at_step=_stall_start(rng, 60, max_steps - 40, steps, config["checkpoint_every"]),
            )
        elif kind == "bad_shard":
            fault["duration_steps"] = 2
            fault["fraction"] = round(rng.uniform(0.4, 0.6), 2)
    tag = "noisy" if noisy else (kind or "healthy")
    return {"run_id": f"hard-{tag}-{index:03d}", "config": config, "fault": fault, "hide_lr": True}


def sample_hard_specs(seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [sample_hard_spec(rng, kind, i) for kind, n in HARD_ALLOCATION.items() for i in range(n)]


# -- running --------------------------------------------------------------------


def run_job(spec: dict[str, Any], timeout: float = 300.0, scratch: Path | None = None) -> dict[str, Any]:
    cmd = [sys.executable, "-m", "gpuops.job.train", "--run-id", spec["run_id"], "--config", json.dumps(spec["config"])]
    if scratch is not None:
        # Real checkpoints, so the logs carry the same "checkpoint step N" lines a live run has.
        cmd += ["--checkpoint-prefix", (scratch / spec["run_id"]).resolve().as_uri()]
    if spec["fault"]:
        cmd += ["--fault", json.dumps(spec["fault"])]
    env = {**os.environ, "GPUOPS_TORCH_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, stdin=subprocess.DEVNULL)
        out, code = proc.stdout + proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode()
        code = None
    # stderr is appended after stdout: a traceback is the last thing a crashing job prints anyway.
    return {**spec, "exit_code": code, "seconds": round(time.monotonic() - t0, 2), "lines": out.splitlines()}


def generate(out: Path, *, seed: int = 7, scale: float = 1.0, workers: int = 4, hard: bool = False) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    specs = sample_hard_specs(seed) if hard else sample_specs(seed, scale)
    path = out / "runs.jsonl.gz"
    done: dict[str, dict] = {}
    if path.exists():
        done = {r["run_id"]: r for r in read_jsonl(path)}
    todo = [s for s in specs if s["run_id"] not in done]
    print(f"{len(specs)} runs, {len(done)} already done, running {len(todo)} with {workers} workers", flush=True)
    scratch = Path(tempfile.mkdtemp(prefix="gpuops-ds-"))
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(run_job, s, 300.0, scratch) for s in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            done[rec["run_id"]] = rec
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done", flush=True)
                write_jsonl(path, (done[s["run_id"]] for s in specs if s["run_id"] in done))
    write_jsonl(path, (done[s["run_id"]] for s in specs))
    shutil.rmtree(scratch, ignore_errors=True)
    return path


# -- parsing and windows ----------------------------------------------------------


def parse_run(rec: dict[str, Any]) -> tuple[dict[str, list[tuple[int, float]]], list[tuple[int, str]]]:
    """Metric series and (step, line) pairs, where a line's step is the last step printed before it."""
    cfg = rec["config"]
    keys = ("loss", "grad_norm", "lr", "step_time", "tokens_per_sec")
    metrics: dict[str, list[tuple[int, float]]] = {k: [] for k in keys}
    lines: list[tuple[int, str]] = []
    step = 0
    for line in rec["lines"]:
        if m := STEP_RE.match(line):
            step = int(m.group(1))
            loss, gn, lr, ms = (float(m.group(i)) for i in (2, 3, 4, 5))
            metrics["loss"].append((step, loss))
            metrics["grad_norm"].append((step, gn))
            metrics["lr"].append((step, lr))
            metrics["step_time"].append((step, ms / 1000))
            if ms > 0:
                metrics["tokens_per_sec"].append((step, cfg["batch_size"] * cfg["block_size"] / (ms / 1000)))
        lines.append((step, line))
    if rec.get("hide_lr"):
        metrics["lr"] = []
    return metrics, lines


def onset(rec: dict[str, Any]) -> int | None:
    """The first step where the fault shows in what an observer sees.

    An LR spike changes the weights at its step, so with the lr column hidden the first loss it
    moves is the next step's. Every other fault shows in its own step.
    """
    fault = rec["fault"]
    if not fault:
        return None
    return fault["at_step"] + (1 if fault["kind"] == "lr_spike" and rec.get("hide_lr") else 0)


def _visible(fault: dict | None, end_step: int, logs: list[str], first: int | None = None) -> bool:
    if not fault:
        return False
    if end_step >= (first if first is not None else fault["at_step"]):
        return True
    marker = MARKERS.get(fault["kind"])
    return bool(marker and any(marker in line for line in logs))


def window_ends(rec: dict[str, Any], last: int, rng: random.Random) -> list[int]:
    """Steps at which to cut the run (the final, whole-run window is added separately)."""
    lo = 20
    if last <= lo:
        return []
    fault = rec["fault"]
    if fault is None:
        return sorted(rng.sample(range(lo, last), min(8, last - lo)))
    a = onset(rec) or fault["at_step"]
    ends: set[int] = set()
    pre = range(lo, max(lo, a - 2))
    n_pre = 2 if fault["kind"] in ("oom", "preemption") else 1
    if len(pre):
        ends.update(rng.sample(pre, min(n_pre, len(pre))))
    if fault["kind"] not in ("oom", "preemption"):
        start = a - 1 if fault["kind"] == "stall" and not fault.get("quiet") else a
        for d in (0, rng.randint(1, 5), rng.randint(6, 15), rng.randint(16, 40), rng.randint(41, 80)):
            if start + d < last:
                ends.add(start + d)
        if last - 1 > start:
            ends.add(rng.randint(start, last - 1))
    return sorted(ends)


def split_for(run_id: str, kind: str | None, by_kind: dict[str | None, list[str]]) -> str:
    ids = by_kind[kind]
    rank = ids.index(run_id)
    n = len(ids)
    n_test = max(1, round(n * 0.1))
    n_val = max(1, round(n * 0.1))
    return "test" if rank < n_test else "val" if rank < n_test + n_val else "train"


def public_run_id(run_id: str) -> str:
    """The name the model sees for a run. The generator's own names ("ds-lr_spike-006")
    say which fault was injected, so they never reach the model's input."""
    return "run-" + hashlib.sha256(run_id.encode()).hexdigest()[:8]


def scrub_logs(logs: Iterable[str], run_id: str) -> list[str]:
    """What a real job's log would show: the run under its public name, and no traceback
    frames from the fault injector (a real OOM comes from the framework, not faults.py)."""
    lines, alias, out, i = list(logs), public_run_id(run_id), [], 0
    while i < len(lines):
        line = lines[i]
        if line.lstrip().startswith('File "'):
            j = i + 1  # the frame's code lines, including the ^^^ markers
            while j < len(lines) and lines[j].startswith("    ") and not lines[j].lstrip().startswith('File "'):
                j += 1
            if "faults.py" in line or any("self.fault." in c for c in lines[i + 1 : j]):
                i = j
                continue
        out.append(line.replace(run_id, alias))
        i += 1
    return out


def build_windows(
    runs: Iterable[dict[str, Any]], *, seed: int = 11, split: str | None = None
) -> Iterator[dict[str, Any]]:
    """Cut runs into labelled windows. `split` puts every window in one split (the hard set)."""
    runs = list(runs)
    by_kind: dict[str | None, list[str]] = {}
    for r in runs:
        kind = r["fault"]["kind"] if r["fault"] else None
        by_kind.setdefault(kind, []).append(r["run_id"])
    for ids in by_kind.values():
        ids.sort(key=lambda x: hashlib.sha256(x.encode()).hexdigest())

    for rec in runs:
        rng = random.Random(f"{seed}:{rec['run_id']}")
        metrics, lines = parse_run(rec)
        if not metrics["loss"]:
            continue
        kind = rec["fault"]["kind"] if rec["fault"] else None
        run_split = split or split_for(rec["run_id"], kind, by_kind)
        last = metrics["loss"][-1][0]
        exit_code = rec["exit_code"]
        final_status = "succeeded" if exit_code == 0 else "failed"

        cuts: list[tuple[str, int | None, str, int | None, list[str]]] = []
        for end in window_ends(rec, last, rng):
            cuts.append((f"s{end}", end, "running", None, [ln for s, ln in lines if s <= end]))
        all_lines = [ln for _, ln in lines]
        cuts.append(("final", None, final_status, exit_code, all_lines))
        if kind in ("oom", "preemption"):
            # Seen by a poller after the job printed its last words but before anyone recorded the exit.
            cuts.append(("dying", None, "running", None, all_lines))

        for tag, end, status, code, logs in cuts:
            end_step = end if end is not None else last
            first = onset(rec)
            visible = _visible(rec["fault"], end_step, logs, first) or (
                tag in ("final", "dying") and kind in ("oom", "preemption")
            )
            cls = FAULT_TO_CLASS[kind] if (kind and visible) else "healthy"
            inp = build_input(
                run_id=public_run_id(rec["run_id"]),
                status=status,
                exit_code=code,
                config=rec["config"],
                metrics=metrics,
                logs=scrub_logs(logs, rec["run_id"]),
                until_step=end,
            )
            yield {
                "id": f"{rec['run_id']}:{tag}",
                "run_id": rec["run_id"],
                "split": run_split,
                "fault": rec["fault"],
                "end_step": end_step,
                "label": {"failure_class": cls, "onset_step": first if cls != "healthy" else None},
                "input": inp.model_dump(mode="json"),
            }


def clean_healthy(rec: dict[str, Any]) -> bool:
    """A healthy-labelled run must really be healthy: it finished, its loss stayed finite and fell."""
    if rec["fault"] is not None:
        return True
    losses = parse_run(rec)[0]["loss"]
    return (
        rec["exit_code"] == 0
        and bool(losses)
        and all(math.isfinite(v) for _, v in losses)
        and losses[-1][1] < losses[0][1]
    )


def fault_shows(rec: dict[str, Any]) -> bool:
    """An LR spike or bad shard must lift the loss above the steps before it, or its label is a guess.

    A small spike can leave training untouched, and then nothing in the run says it happened.
    The bar is the same one the outlier lines in the input use.
    """
    fault = rec["fault"]
    if not fault or fault["kind"] not in ("lr_spike", "bad_shard"):
        return True
    losses = dict(parse_run(rec)[0]["loss"])
    first = onset(rec) or fault["at_step"]
    before = [losses[s] for s in range(first - JUMP_HISTORY, first) if s in losses and math.isfinite(losses[s])]
    span = 10 if fault["kind"] == "lr_spike" else fault.get("duration_steps", 1)
    after = [losses[s] for s in range(first, first + span) if s in losses]
    if len(before) < JUMP_HISTORY // 2 or not after:
        return False
    return any(not math.isfinite(v) or v > statistics.median(before) * JUMP_FACTOR for v in after)


def windows(out: Path, *, seed: int = 11, hard: bool = False) -> Path:
    runs = list(read_jsonl(out / "runs.jsonl.gz"))
    # A healthy run that diverged on its own isn't healthy, and there is no class for it; a spike or
    # shard that left the loss alone has nothing in the run to show for it. Either would carry a
    # wrong label, so they leave the set.
    dropped = [r["run_id"] for r in runs if not clean_healthy(r) or not fault_shows(r)]
    runs = [r for r in runs if r["run_id"] not in dropped]
    rows = list(build_windows(runs, seed=seed, split="hard" if hard else None))
    path = out / "windows.jsonl.gz"
    write_jsonl(path, rows)
    stats: dict[str, Any] = {"generator_version": GENERATOR_VERSION, "windows": len(rows), "splits": {}}
    for split in ("hard",) if hard else ("train", "val", "test"):
        part = [r for r in rows if r["split"] == split]
        stats["splits"][split] = {
            "windows": len(part),
            "runs": len({r["run_id"] for r in part}),
            "classes": dict(sorted(Counter(r["label"]["failure_class"] for r in part).items())),
        }
    stats["runs"] = len({r["run_id"] for r in rows})
    stats["dropped_runs"] = dropped
    stats["sha256"] = {p.name: sha256_file(p) for p in (out / "runs.jsonl.gz", path)}
    (out / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    return path


# -- SFT files ----------------------------------------------------------------------


def target_for(row: dict[str, Any], rationale: dict[str, Any] | None = None) -> tuple[Diagnosis, str]:
    """The assistant turn for a window: the template, with the teacher's wording if it passed its checks."""
    inp = DiagnosisInput.model_validate(row["input"])
    lab = row["label"]
    base = template(inp, lab["failure_class"], lab["onset_step"])
    if not rationale:
        return base, "template"
    merged = base.model_copy(
        update={
            "evidence": rationale["evidence"],
            "root_cause": rationale["root_cause"],
            "recommended_action": rationale["recommended_action"],
            "confidence": rationale["confidence"],
        }
    )
    return Diagnosis.model_validate(merged.model_dump()), "teacher"


def chat_example(row: dict[str, Any], target: Diagnosis) -> dict[str, Any]:
    inp = DiagnosisInput.model_validate(row["input"])
    return {
        "id": row["id"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": render(inp)},
            {"role": "assistant", "content": target.model_dump_json()},
        ],
    }


def sft(out: Path, rationales: Path | None = None) -> dict[str, int]:
    rows = list(read_jsonl(out / "windows.jsonl.gz"))
    teacher: dict[str, dict] = {}
    if rationales and rationales.exists():
        for r in read_jsonl(rationales):
            if r.get("ok"):
                teacher[r["id"]] = r["rationale"]
    sft_dir = out / "sft"
    sft_dir.mkdir(exist_ok=True)
    counts: Counter[str] = Counter()
    for split in ("train", "val", "test"):
        examples = []
        for row in (r for r in rows if r["split"] == split):
            target, source = target_for(row, teacher.get(row["id"]))
            counts[source] += 1
            examples.append(chat_example(row, target))
        with (sft_dir / f"{split}.jsonl").open("w") as fh:
            for ex in examples:
                fh.write(json.dumps(ex) + "\n")
        counts[split] = len(examples)
    print(dict(counts))
    return dict(counts)


def check_rationale(row: dict[str, Any], rationale: dict[str, Any]) -> str | None:
    """Why a teacher rationale cannot be used, or None if it is fine."""
    try:
        target, _ = target_for(row, rationale)
    except Exception as exc:  # pydantic gives a readable message
        return f"invalid: {exc}"
    if not grounded(target.evidence, render(DiagnosisInput.model_validate(row["input"]))):
        return "evidence cites numbers that are not in the input"
    return None


# -- io -------------------------------------------------------------------------------


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:  # type: ignore[operator]
        for line in fh:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix == ".gz":
        # mtime=0 keeps the file byte-identical across runs with the same content.
        with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            for row in rows:
                gz.write((json.dumps(row) + "\n").encode())
    else:
        with open(tmp, "w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="run the fault-injected jobs")
    g.add_argument("--out", type=Path, default=Path("data/diagnosis"))
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--scale", type=float, default=1.0, help="multiply the number of runs per kind")
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--hard", action="store_true", help="the hard held-out set (use --out data/diagnosis/hard)")
    w = sub.add_parser("windows", help="cut runs into labelled windows")
    w.add_argument("--out", type=Path, default=Path("data/diagnosis"))
    w.add_argument("--hard", action="store_true", help="put every window in the `hard` split")
    s = sub.add_parser("sft", help="write chat-format train/val/test files")
    s.add_argument("--out", type=Path, default=Path("data/diagnosis"))
    s.add_argument("--rationales", type=Path, default=None, help="teacher output from gpuops.diagnose.teacher")
    args = p.parse_args(argv)
    if args.cmd == "generate":
        generate(args.out, seed=args.seed, scale=args.scale, workers=args.workers, hard=args.hard)
    elif args.cmd == "windows":
        windows(args.out, hard=args.hard)
    else:
        sft(args.out, args.rationales)
    return 0


if __name__ == "__main__":
    sys.exit(main())
