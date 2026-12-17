"""Teacher rationales: Claude rewrites the evidence and explanation for each window.

    python -m gpuops.diagnose.teacher plan                 # free: counts requests and estimates cost
    python -m gpuops.diagnose.teacher run --max-usd 8.00   # paid: sends batches until done or at the cap

Run this yourself, signed in with `ant auth login` or with ANTHROPIC_API_KEY set
in your own shell. The labels never come from the teacher: it is told the true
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

from .batch import CappedBatchRunner, CapReached, Item, plan
from .dataset import check_rationale, read_jsonl, target_for
from .schema import CLASS_GLOSSARY, DiagnosisInput
from .window import render

DEFAULT_MODEL = "claude-opus-5-5"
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


def request_for(row: dict[str, Any], model: str = DEFAULT_MODEL) -> Item:
    inp = DiagnosisInput.model_validate(row["input"])
    draft, _ = target_for(row)
    cls = row["label"]["failure_class"]
    user = (
        f"{render(inp)}\n\n---\nCorrect diagnosis: {cls} ({CLASS_GLOSSARY[cls]}), "
        f"onset step {row['label']['onset_step']}.\n"
        f"Plain draft:\n{draft.model_dump_json(include={'evidence', 'root_cause', 'recommended_action', 'confidence'})}"
    )
    return Item(
        custom_id=row["id"].replace(":", "__"),
        params={
            "model": model,
            "max_tokens": MAX_TOKENS,
            "system": TEACHER_SYSTEM,
            "messages": [{"role": "user", "content": user}],
            # Low effort: the answer is given, this is a writing task.
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": RATIONALE_SCHEMA}},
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


def collect(data: Path, raw: Path, out: Path) -> dict[str, int]:
    """Check every teacher answer and write rationales.jsonl (one line per window, last answer wins)."""
    rows = {r["id"]: r for r in teacher_rows(data)}
    answers: dict[str, dict[str, Any]] = {}
    if raw.exists():
        for a in read_jsonl(raw):
            answers[a["custom_id"].replace("__", ":")] = a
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run", "collect"):
        s = sub.add_parser(name)
        s.add_argument("--data", type=Path, default=Path("data/diagnosis"))
        s.add_argument("--model", default=DEFAULT_MODEL)
        s.add_argument("--max-usd", type=float, default=8.00, help="hard cap on total spend (default 8.00)")
        s.add_argument("--limit", type=int, default=None, help="only the first N windows")
    args = p.parse_args(argv)

    work = args.data / "teacher"
    work.mkdir(exist_ok=True)
    rows = teacher_rows(args.data)[: args.limit]
    items = [request_for(r, args.model) for r in rows]

    if args.cmd == "plan":
        pl = plan(items, args.max_usd, EXPECTED_OUTPUT_TOKENS)
        print(f"model {args.model}, batch prices")
        print(f"requests: {pl.requests} (train and val windows)")
        print(f"estimated input tokens: {pl.est_input_tokens:,}")
        print(f"expected cost: about ${pl.expected_usd:.2f} (assuming ~{EXPECTED_OUTPUT_TOKENS} output tokens each)")
        print(f"worst case: ${pl.worst_case_usd:.2f} (every answer using all {MAX_TOKENS} tokens)")
        print(f"cap: ${args.max_usd:.2f}; expected to cover about {pl.fit_in_cap_expected} of {pl.requests} requests")
        return 0

    raw = work / "answers.jsonl"
    if args.cmd == "run":
        import anthropic  # only needed for the paid step

        runner = CappedBatchRunner(anthropic.Anthropic(), work / "state.json", raw, max_usd=args.max_usd)
        try:
            runner.run(items)
        except CapReached as exc:
            print(f"cap reached: {exc}. The rest keep their template text.")
        print(f"spent ${runner.spent:.2f}")
    counts = collect(args.data, raw, work / "rationales.jsonl")
    print(f"rationales: {counts}. Next: python -m gpuops.diagnose.dataset sft --rationales {work / 'rationales.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
