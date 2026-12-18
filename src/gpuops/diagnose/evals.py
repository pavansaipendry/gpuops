"""Score diagnosers on the held-out test windows.

    python -m gpuops.diagnose.evals run --backend rules                       # free
    python -m gpuops.diagnose.evals run --backend ollama:llama3.2:3b          # free, local: the base 3B model
    python -m gpuops.diagnose.evals run --backend ollama:gpuops-diag          # free, local: the fine-tuned model
    python -m gpuops.diagnose.evals run --backend anthropic:claude-haiku-5-5 --max-usd 0.25   # paid, your credentials
    python -m gpuops.diagnose.evals report                                     # table of everything scored so far

Every backend gets the same system prompt and the same rendered window. Hosted
models go through the Batches API under a hard cap (see gpuops.diagnose.batch)
with structured outputs, and with no refusal fallback: an eval scores one model,
so a refusal counts as a miss rather than being answered by a different model.

Metrics:
- valid: share of answers that parse into a Diagnosis.
- accuracy and macro-F1 over the 7 failure classes (an invalid answer is wrong).
- action: share with the right next action.
- onset: among correct non-healthy answers, share whose onset step is within
  max(3, 5% of the true step) of the truth.
- grounded: share of valid answers whose every evidence line cites a number
  that is actually in the input.
- latency: median and p95 per answer, for local backends.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .batch import CappedBatchRunner, CapReached, Item, plan, usage_usd
from .dataset import read_jsonl
from .ollama import DiagnoserError, OllamaDiagnoser, modal_proxy_headers
from .rules import RuleDiagnoser
from .schema import ACTION_FOR, FAILURE_CLASSES, Diagnosis, DiagnosisInput, diagnosis_json_schema
from .targets import grounded
from .window import SYSTEM_PROMPT, render

ANTHROPIC_MAX_TOKENS = 4000


def test_rows(data: Path, split: str = "test", limit: int | None = None) -> list[dict[str, Any]]:
    """The windows of one split. With a limit, an evenly spaced sample across the whole split.

    The file is grouped by fault kind, so the first N windows would all be healthy ones.
    """
    rows = [r for r in read_jsonl(data / "windows.jsonl.gz") if r["split"] == split]
    if limit is None or limit >= len(rows):
        return rows
    return [rows[i * len(rows) // limit] for i in range(limit)]


def slug(backend: str) -> str:
    return backend.replace(":", "_").replace("/", "_")


# -- predicting ----------------------------------------------------------------------


def local_diagnoser(backend: str, ollama_url: str) -> Any:
    if backend == "rules":
        diagnoser: Any = RuleDiagnoser()
    elif backend.startswith("ollama:"):
        diagnoser = OllamaDiagnoser(backend.removeprefix("ollama:"), ollama_url, headers=modal_proxy_headers())
    else:
        raise ValueError(f"unknown backend {backend}")
    return diagnoser


def predict_one(diagnoser: Any, row: dict[str, Any]) -> dict[str, Any]:
    inp = DiagnosisInput.model_validate(row["input"])
    t0 = time.perf_counter()
    try:
        d = diagnoser.diagnose(inp)
        pred: dict[str, Any] = {"id": row["id"], "ok": True, "diagnosis": d.model_dump()}
    except DiagnoserError as exc:
        pred = {"id": row["id"], "ok": False, "error": str(exc)}
    pred["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return pred


def predict_local(backend: str, rows: list[dict[str, Any]], ollama_url: str) -> list[dict[str, Any]]:
    diagnoser = local_diagnoser(backend, ollama_url)
    preds = []
    for i, row in enumerate(rows, 1):
        preds.append(predict_one(diagnoser, row))
        if i % 25 == 0:
            print(f"  {i}/{len(rows)}", flush=True)
    return preds


def predict_in_batches(
    backend: str, rows: list[dict[str, Any]], ollama_url: str, cache: Path, batch: int, pause: float
) -> list[dict[str, Any]] | None:
    """Answer at most `batch` windows not answered before, saving each answer as it comes.

    Returns every prediction once all of `rows` are answered, else None. Run it again for the next batch.
    """
    done = {p["id"]: p for p in read_jsonl(cache)} if cache.exists() else {}
    # Take the classes in turn, so a run stopped early still has a mix of faults in it.
    by_class: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r["id"] not in done:
            by_class.setdefault(r["label"]["failure_class"], []).append(r)
    queues = list(by_class.values())
    todo = []
    while queues and len(todo) < batch:
        todo.extend(q.pop(0) for q in queues[: batch - len(todo)])
        queues = [q for q in queues if q]
    diagnoser = local_diagnoser(backend, ollama_url) if todo else None
    with cache.open("a") as fh:
        for i, row in enumerate(todo):
            if i and pause:
                time.sleep(pause)
            pred = predict_one(diagnoser, row)
            fh.write(json.dumps(pred) + "\n")
            fh.flush()
            done[row["id"]] = pred
            n = sum(r["id"] in done for r in rows)
            print(f"  {n}/{len(rows)} {row['label']['failure_class']}: {pred['latency_ms'] / 1000:.1f} s", flush=True)
    left = sum(r["id"] not in done for r in rows)
    if left:
        print(f"{len(rows) - left} of {len(rows)} windows answered. Run the same command again for the next batch.")
        return None
    return [done[r["id"]] for r in rows]


def anthropic_item(row: dict[str, Any], model: str, effort: str) -> Item:
    inp = DiagnosisInput.model_validate(row["input"])
    return Item(
        custom_id=row["id"].replace(":", "__"),
        params={
            "model": model,
            "max_tokens": ANTHROPIC_MAX_TOKENS,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": render(inp)}],
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": diagnosis_json_schema()}},
        },
    )


def parse_answer(answer: dict[str, Any] | None) -> tuple[Diagnosis | None, str | None]:
    if answer is None:
        return None, "no answer"
    if answer["type"] != "succeeded":
        return None, answer.get("error") or answer["type"]
    if answer.get("stop_reason") in ("refusal", "max_tokens"):
        return None, answer["stop_reason"]
    try:
        return Diagnosis.model_validate_json(answer["text"]), None
    except ValidationError as exc:
        return None, f"invalid: {exc.errors()[0]['msg']}"


# -- scoring -------------------------------------------------------------------------


def score(rows: list[dict[str, Any]], preds: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {p["id"]: p for p in preds}
    n = len(rows)
    tp = dict.fromkeys(FAILURE_CLASSES, 0)
    fp = dict.fromkeys(FAILURE_CLASSES, 0)
    fn = dict.fromkeys(FAILURE_CLASSES, 0)
    valid = correct = action_ok = onset_ok = onset_n = grounded_n = 0
    for row in rows:
        gold = row["label"]["failure_class"]
        p = by_id.get(row["id"])
        d = Diagnosis.model_validate(p["diagnosis"]) if p and p.get("ok") else None
        if d is None:
            fn[gold] += 1
            continue
        valid += 1
        if grounded(d.evidence, render(DiagnosisInput.model_validate(row["input"]))):
            grounded_n += 1
        if d.action == ACTION_FOR[gold]:
            action_ok += 1
        if d.failure_class == gold:
            correct += 1
            tp[gold] += 1
            if gold != "healthy":
                onset_n += 1
                truth = row["label"]["onset_step"]
                if d.onset_step is not None and abs(d.onset_step - truth) <= max(3, 0.05 * truth):
                    onset_ok += 1
        else:
            fp[d.failure_class] += 1
            fn[gold] += 1
    per_class = {}
    for c in FAILURE_CLASSES:
        prec = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
        rec = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[c] = {
            "precision": round(prec, 3),
            "recall": round(rec, 3),
            "f1": round(f1, 3),
            "support": tp[c] + fn[c],
        }
    present = [c for c in FAILURE_CLASSES if per_class[c]["support"]]
    lat = sorted(p["latency_ms"] for p in preds if p.get("latency_ms") is not None)
    return {
        "n": n,
        "valid": round(valid / n, 3) if n else 0.0,
        "accuracy": round(correct / n, 3) if n else 0.0,
        "macro_f1": round(statistics.fmean(per_class[c]["f1"] for c in present), 3) if present else 0.0,
        "action": round(action_ok / n, 3) if n else 0.0,
        "onset": round(onset_ok / onset_n, 3) if onset_n else None,
        "grounded": round(grounded_n / valid, 3) if valid else None,
        "latency_ms_p50": round(statistics.median(lat), 1) if lat else None,
        "latency_ms_p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1) if lat else None,
        "per_class": per_class,
    }


# -- report --------------------------------------------------------------------------


def report(results: Path) -> str:
    rows = []
    for f in sorted(results.glob("*.score.json")):
        rows.append(json.loads(f.read_text()))
    head = (
        "| Backend | n | Valid JSON | Accuracy | Macro-F1 | Right action | Onset | Grounded | p50 ms | Cost |\n"
        "|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [head]
    for r in rows:
        s = r["score"]

        def pct(x: float | None) -> str:
            return "-" if x is None else f"{x * 100:.1f}%"

        cost = "free" if r.get("cost_usd") is None else f"${r['cost_usd']:.2f}"
        lines.append(
            f"| {r['backend']} | {s['n']} | {pct(s['valid'])} | {pct(s['accuracy'])} | {s['macro_f1']:.3f} | "
            f"{pct(s['action'])} | {pct(s['onset'])} | {pct(s['grounded'])} | {s['latency_ms_p50'] or '-'} | {cost} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--backend", required=True, help="rules | ollama:<model> | anthropic:<model>")
    r.add_argument("--data", type=Path, default=Path("data/diagnosis"))
    r.add_argument("--split", default="test")
    r.add_argument("--limit", type=int, default=None, help="an evenly spaced sample of N windows")
    r.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    r.add_argument("--batch", type=int, default=None, help="local backends: answer only N more windows, then stop")
    r.add_argument(
        "--saved-only", action="store_true", help="with --batch: score the windows answered so far, run nothing"
    )
    r.add_argument("--pause", type=float, default=0.0, help="with --batch: seconds to rest between windows")
    r.add_argument("--max-usd", type=float, default=0.25, help="hard cap for anthropic backends (default 0.25)")
    r.add_argument("--effort", default="low", help="anthropic effort level (default low: this is classification)")
    r.add_argument("--plan", action="store_true", help="anthropic: print the cost estimate and stop")
    wr = sub.add_parser("wrong", help="list the windows a saved run got wrong, without running any model")
    wr.add_argument(
        "preds", type=Path, help="a preds or batches file, a * pattern, or a folder of preds.rank*.jsonl shards"
    )
    wr.add_argument("--data", type=Path, default=Path("data/diagnosis"))
    wr.add_argument("--only", type=Path, default=None, help="only the windows that appear in this other preds file")
    rep = sub.add_parser("report")
    rep.add_argument("--data", type=Path, default=Path("data/diagnosis"))
    args = p.parse_args(argv)

    results = args.data / "evals"
    results.mkdir(exist_ok=True)
    if args.cmd == "wrong":
        truth = {r["id"]: r for r in read_jsonl(args.data / "windows.jsonl.gz")}
        keep = {p["id"] for p in read_jsonl(args.only)} if args.only else set(truth)
        files = (
            sorted(args.preds.rglob("preds*.jsonl"))
            if args.preds.is_dir()
            else sorted(args.preds.parent.glob(args.preds.name))
        )
        preds = []
        for f in files:
            got, bad = [], 0
            for line in f.read_text(errors="replace").splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    bad += line.strip() != ""
                    continue
                if isinstance(rec, dict) and "id" in rec:
                    got.append(rec)
            print(f"read {len(got)} answers from {f}" + (f" (skipped {bad} other lines)" if bad else ""))
            preds += got
        preds = [p for p in preds if p["id"] in truth and p["id"] in keep]
        bad = 0
        for p in preds:
            label = truth[p["id"]]["label"]
            d = p.get("diagnosis") or {}
            if p.get("ok") and d.get("failure_class") == label["failure_class"]:
                continue
            bad += 1
            print(
                f"{p['id']}: truth {label['failure_class']} at {label['onset_step']}, "
                f"model {d.get('failure_class', 'no answer')} at {d.get('onset_step')}"
            )
            for line in d.get("evidence", [])[:3]:
                print(f"    - {line}")
            if not p.get("ok"):
                print(f"    error: {p.get('error')}")
        print(f"{bad} wrong out of {len(preds)}")
        if args.only:

            def right(p: dict[str, Any]) -> bool:
                cls = (p.get("diagnosis") or {}).get("failure_class")
                return bool(p.get("ok")) and cls == truth[p["id"]]["label"]["failure_class"]

            other_missed = [p["id"] for p in read_jsonl(args.only) if p["id"] in truth and not right(p)]
            mine = {p["id"]: p for p in preds}
            print(f"\nThe {len(other_missed)} windows that {args.only.name} got wrong, in this run:")
            for wid in other_missed:
                p = mine.get(wid)
                said = "not in this file" if p is None else "right" if right(p) else "also wrong"
                print(f"  {wid}: {said}")
        return 0
    if args.cmd == "report":
        print(report(results))
        return 0

    rows = test_rows(args.data, args.split, args.limit)
    mix = Counter(r["label"]["failure_class"] for r in rows)
    print(f"{len(rows)} {args.split} windows: " + ", ".join(f"{k} {v}" for k, v in sorted(mix.items())))
    cost: float | None = None
    if args.backend.startswith("anthropic:"):
        model = args.backend.removeprefix("anthropic:")
        items = [anthropic_item(row, model, args.effort) for row in rows]
        if args.plan:
            pl = plan(items, args.max_usd, 800)
            print(f"{pl.requests} requests, about ${pl.expected_usd:.2f} expected, ${pl.worst_case_usd:.2f} worst case")
            return 0
        import anthropic  # only needed for the paid step

        raw = results / f"{slug(args.backend)}.answers.jsonl"
        runner = CappedBatchRunner(
            anthropic.Anthropic(), results / f"{slug(args.backend)}.state.json", raw, max_usd=args.max_usd
        )
        try:
            runner.run(items)
        except CapReached as exc:
            print(f"cap reached: {exc}; unsent windows count as misses")
        answers = {a["custom_id"].replace("__", ":"): a for a in read_jsonl(raw)} if raw.exists() else {}
        preds = []
        for row in rows:
            d, err = parse_answer(answers.get(row["id"]))
            diag = d.model_dump() if d else None
            preds.append({"id": row["id"], "ok": d is not None, "diagnosis": diag, "error": err})
        cost = sum(usage_usd(model, a["usage"]) for a in answers.values() if a.get("usage"))
    elif args.batch and args.saved_only:
        cache = results / f"{slug(args.backend)}.{args.split}.{len(rows)}.batches.jsonl"
        saved = {p["id"]: p for p in read_jsonl(cache)} if cache.exists() else {}
        rows = [r for r in rows if r["id"] in saved]
        if not rows:
            print("no saved answers for this --limit and --split")
            return 1
        mix = Counter(r["label"]["failure_class"] for r in rows)
        print(f"scoring the {len(rows)} saved answers: " + ", ".join(f"{k} {v}" for k, v in sorted(mix.items())))
        preds = [saved[r["id"]] for r in rows]
    elif args.batch:
        tag = f"{slug(args.backend)}.{args.split}.{len(rows)}"
        got = predict_in_batches(
            args.backend, rows, args.ollama_url, results / f"{tag}.batches.jsonl", args.batch, args.pause
        )
        if got is None:
            return 0
        preds = got
    else:
        preds = predict_local(args.backend, rows, args.ollama_url)

    with (results / f"{slug(args.backend)}.preds.jsonl").open("w") as fh:
        for pr in preds:
            fh.write(json.dumps(pr) + "\n")
    s = score(rows, preds)
    out = {"backend": args.backend, "split": args.split, "score": s, "cost_usd": cost}
    (results / f"{slug(args.backend)}.score.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in s.items() if k != "per_class"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
