"""Teacher rationales: a large model rewrites the evidence and explanation for each window.

    python -m gpuops.diagnose.teacher plan                 # free: counts requests and estimates cost
    python -m gpuops.diagnose.teacher run --max-usd 8.00   # paid: sends requests until done or at the cap

Two providers, both under the same kind of hard cap:

    --provider anthropic   Claude through the Batches API (default). Sign in with
                           `ant auth login` or set ANTHROPIC_API_KEY in your own shell.
    --provider deepseek    DeepSeek's chat API. Set DEEPSEEK_API_KEY in your own shell.

The labels never come from the teacher: it is told the true
failure class and onset (from the fault injector) and only writes the wording.
Every rationale is checked before use: valid JSON, 1 to 4 evidence lines, and
every evidence line must cite a number that appears in the window. A window
whose rationale fails a check keeps its plain template text.

Only train and val windows go to the teacher. Test windows are scored against
labels, so they need no rationale.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from . import deepseek
from .batch import CappedBatchRunner, CapReached, Item, plan
from .dataset import check_rationale, read_jsonl, target_for
from .schema import CLASS_GLOSSARY, DiagnosisInput
from .window import render

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_MODELS = {"anthropic": DEFAULT_MODEL, "deepseek": "deepseek-v4-pro"}
MAX_TOKENS = 1500
EXPECTED_OUTPUT_TOKENS = 450

TEACHER_SYSTEM = """You write the explanation half of training examples for a small model that diagnoses ML \
training runs. For each example you get the run's input exactly as the small model will see it, the correct \
failure class and onset step, and a plain draft. Write a better explanation of that same diagnosis.

Rules:
- Never change the class or the onset step. Explain them.
- evidence: 1 to 4 short facts. Every one must quote a step number or value that appears in the input text, \
written the same way. Prefer the facts that tell this class apart from the others.
- root_cause: one or two plain sentences on the mechanism, specific to this run.
- recommended_action: one or two sentences an operator can act on now: which checkpoint to go back to, which \
setting to change and to roughly what.
- confidence: lower it when the window shows little yet, for example when the failure is only one step old.
- Write as if you are diagnosing a live run. Do not mention that the answer was given to you, that the fault \
was injected, or the draft."""

RATIONALE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "evidence": {"type": "array", "items": {"type": "string"}},
        "root_cause": {"type": "string"},
        "recommended_action": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["evidence", "root_cause", "recommended_action", "confidence"],
    "additionalProperties": False,
}


# DeepSeek's JSON mode does not take a schema, so the shape goes in the prompt (which must say "json").
DEEPSEEK_FORMAT = """

Reply with one json object and nothing else, in exactly this shape:
{"evidence": ["...", "..."], "root_cause": "...", "recommended_action": "...", "confidence": 0.8}
confidence is a number from 0 to 1."""


def _user_text(row: dict[str, Any]) -> str:
    inp = DiagnosisInput.model_validate(row["input"])
    draft, _ = target_for(row)
    cls = row["label"]["failure_class"]
    return (
        f"{render(inp)}\n\n---\nCorrect diagnosis: {cls} ({CLASS_GLOSSARY[cls]}), "
        f"onset step {row['label']['onset_step']}.\n"
        f"Plain draft:\n{draft.model_dump_json(include={'evidence', 'root_cause', 'recommended_action', 'confidence'})}"
    )


def _custom_id(row: dict[str, Any]) -> str:
    return row["id"].replace(":", "__")


def request_for(row: dict[str, Any], model: str = DEFAULT_MODEL) -> Item:
    return Item(
        custom_id=_custom_id(row),
        params={
            "model": model,
            "max_tokens": MAX_TOKENS,
            "system": TEACHER_SYSTEM,
            "messages": [{"role": "user", "content": _user_text(row)}],
            # Low effort: the answer is given, this is a writing task.
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": RATIONALE_SCHEMA}},
        },
    )


def deepseek_request_for(row: dict[str, Any], model: str = DEFAULT_MODELS["deepseek"]) -> Item:
    return Item(
        custom_id=_custom_id(row),
        params={
            "model": model,
            "max_tokens": MAX_TOKENS,
            "messages": [
                {"role": "system", "content": TEACHER_SYSTEM + DEEPSEEK_FORMAT},
                {"role": "user", "content": _user_text(row)},
            ],
            "response_format": {"type": "json_object"},
            # Thinking is on by default; this is a writing task with the answer given, and thinking
            # tokens would be billed as output.
            "thinking": {"type": "disabled"},
            "stream": False,
        },
    )


def teacher_rows(data: Path) -> list[dict[str, Any]]:
    """Train and val windows, failures first.

    If the cap stops the run early, the windows left on their template text are
    healthy ones, whose plain wording loses the least. Within each group the
    order is a fixed hash, so a rerun asks for the same windows.
    """
    rows = [r for r in read_jsonl(data / "windows.jsonl.gz") if r["split"] in ("train", "val")]
    return sorted(
        rows,
        key=lambda r: (
            r["label"]["failure_class"] == "healthy",
            hashlib.sha256(r["id"].encode()).hexdigest(),
        ),
    )


def collect(data: Path, raw: Path | list[Path], out: Path) -> dict[str, int]:
    """Check every teacher answer and write rationales.jsonl (one line per window).

    With several answer files (one per provider), a later succeeded answer wins over an
    earlier one, and an error never replaces a succeeded answer.
    """
    rows = {r["id"]: r for r in teacher_rows(data)}
    answers: dict[str, dict[str, Any]] = {}
    for path in [raw] if isinstance(raw, Path) else raw:
        if not path.exists():
            continue
        for a in read_jsonl(path):
            wid = a["custom_id"].replace("__", ":")
            if a["type"] == "succeeded" or answers.get(wid, {}).get("type") != "succeeded":
                answers[wid] = a
    counts = {"ok": 0, "rejected": 0, "missing": 0}
    with out.open("w") as fh:
        for wid, row in rows.items():
            a = answers.get(wid)
            rec: dict[str, Any] = {"id": wid, "ok": False}
            if a is None:
                counts["missing"] += 1
                continue
            if a["type"] != "succeeded":
                rec["reason"] = a.get("error") or a["type"]
            elif a.get("stop_reason") == "refusal":
                rec["reason"] = "refused"
            elif a.get("stop_reason") == "max_tokens":
                rec["reason"] = "cut off at max_tokens"
            else:
                try:
                    rationale = json.loads(a["text"])
                except json.JSONDecodeError:
                    rec["reason"] = "not JSON"
                else:
                    reason = check_rationale(row, rationale)
                    rec.update(ok=reason is None, reason=reason, rationale=rationale)
            counts["ok" if rec["ok"] else "rejected"] += 1
            fh.write(json.dumps(rec) + "\n")
    return counts


RAW_FILES = {"anthropic": "answers.jsonl", "deepseek": "deepseek.answers.jsonl"}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run", "collect"):
        s = sub.add_parser(name)
        s.add_argument("--data", type=Path, default=Path("data/diagnosis"))
        s.add_argument("--provider", choices=("anthropic", "deepseek"), default="anthropic")
        s.add_argument("--model", default=None, help="default: claude-opus-5-5, or deepseek-v4-pro with deepseek")
        s.add_argument("--max-usd", type=float, default=8.00, help="hard cap on total spend (default 8.00)")
        s.add_argument("--limit", type=int, default=None, help="only the first N windows")
        s.add_argument("--workers", type=int, default=8, help="parallel requests (deepseek only)")
    args = p.parse_args(argv)

    model = args.model or DEFAULT_MODELS[args.provider]
    work = args.data / "teacher"
    work.mkdir(exist_ok=True)
    rows = teacher_rows(args.data)[: args.limit]
    make = deepseek_request_for if args.provider == "deepseek" else request_for
    items = [make(r, model) for r in rows]

    if args.cmd == "plan":
        if args.provider == "deepseek":
            dp = deepseek.plan(items, args.max_usd, EXPECTED_OUTPUT_TOKENS)
            print(f"model {model}, DeepSeek prices (peak hours cost double)")
            print(f"requests: {dp.requests} (train and val windows)")
            print(f"estimated input tokens: {dp.est_input_tokens:,}")
            print(
                f"expected cost: about ${dp.expected_offpeak_usd:.2f} off-peak, ${dp.expected_peak_usd:.2f} at peak "
                f"(assuming ~{EXPECTED_OUTPUT_TOKENS} output tokens each)"
            )
            print(f"worst case: ${dp.worst_case_usd:.2f} (every answer using all {MAX_TOKENS} tokens, at peak)")
            print(f"cap: ${args.max_usd:.2f}; expected to cover about {dp.fit_in_cap_expected} of {dp.requests}")
            return 0
        pl = plan(items, args.max_usd, EXPECTED_OUTPUT_TOKENS)
        print(f"model {model}, batch prices")
        print(f"requests: {pl.requests} (train and val windows)")
        print(f"estimated input tokens: {pl.est_input_tokens:,}")
        print(f"expected cost: about ${pl.expected_usd:.2f} (assuming ~{EXPECTED_OUTPUT_TOKENS} output tokens each)")
        print(f"worst case: ${pl.worst_case_usd:.2f} (every answer using all {MAX_TOKENS} tokens)")
        print(f"cap: ${args.max_usd:.2f}; expected to cover about {pl.fit_in_cap_expected} of {pl.requests} requests")
        return 0

    raws = [work / RAW_FILES[name] for name in ("anthropic", "deepseek")]
    if args.cmd == "run":
        raw = work / RAW_FILES[args.provider]
        if args.provider == "deepseek":
            with deepseek.client_from_env() as client:
                runner = deepseek.CappedDeepSeekRunner(client, raw, max_usd=args.max_usd, workers=args.workers)
                try:
                    runner.run(items)
                except CapReached as exc:
                    print(f"cap reached: {exc}. The rest keep their template text.")
                spent = runner.spent
        else:
            import anthropic  # only needed for the paid step

            runner = CappedBatchRunner(anthropic.Anthropic(), work / "state.json", raw, max_usd=args.max_usd)
            try:
                runner.run(items)
            except CapReached as exc:
                print(f"cap reached: {exc}. The rest keep their template text.")
            spent = runner.spent
        print(f"spent ${spent:.2f} (recorded at the highest rate, so the bill can be lower)")
    counts = collect(args.data, raws, work / "rationales.jsonl")
    print(f"rationales: {counts}, written to {work / 'rationales.jsonl'}")
    print("Next: commit that file; `modal run training/modal_app.py::main` builds the training set from it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
