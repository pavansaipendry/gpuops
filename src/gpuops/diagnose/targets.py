"""Training targets for labelled windows.

The label (failure class and onset step) always comes from the fault injector.
This module writes a plain, grounded explanation from what the window shows,
so the dataset is usable without any API spend. The teacher step can later
replace the evidence and wording with richer text, but never the label.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from .schema import ACTION_FOR, Diagnosis, DiagnosisInput, FailureClass, MetricRow

NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?|nan|inf")


def parse_cell(cell: str) -> tuple[float | None, float | None]:
    """'3.91 (4.2)' -> (3.91, 4.2); 'nan' -> (nan, nan); '0.003..0.24' -> (0.003, 0.24); '-' -> (None, None)."""
    cell = cell.split(",")[0].strip()
    if cell in ("-", ""):
        return None, None
    if cell in ("nan", "inf", "-inf"):
        v = float(cell)
        return v, v
    if ".." in cell:
        lo, hi = cell.split("..")
        return float(lo), float(hi)
    m = re.match(r"^(\S+)(?: \((\S+)\))?$", cell)
    if not m:
        return None, None
    mean = float(m.group(1))
    return mean, float(m.group(2)) if m.group(2) else mean


def _first_row(rows: Sequence[MetricRow], pred) -> MetricRow | None:
    return next((r for r in rows if pred(r)), None)


def _log(inp: DiagnosisInput, needle: str) -> str | None:
    return next((line for line in inp.log_tail if needle in line), None)


def _last_checkpoint_before(inp: DiagnosisInput, step: int | None) -> int | None:
    if step is None:
        return None
    seen = [int(m.group(1)) for line in inp.log_tail if (m := re.match(r"checkpoint step (\d+)", line))]
    before = [s for s in seen if s < step]
    if before:
        return max(before)
    every = inp.config.get("checkpoint_every")
    if isinstance(every, int) and every > 0:
        k = ((step - 1) // every) * every
        return k or None
    return None


def _rollback(inp: DiagnosisInput, onset: int | None) -> str:
    ck = _last_checkpoint_before(inp, onset)
    return f"the checkpoint at step {ck}" if ck else "the newest checkpoint saved before the failure"


def _loss_trend(inp: DiagnosisInput) -> str | None:
    rows = [r for r in inp.summary if parse_cell(r.loss)[0] is not None]
    if len(rows) < 2:
        return None
    a, b = rows[0], rows[-1]
    start, end = parse_cell(a.loss)[0], parse_cell(b.loss)[0]
    return f"loss went from {start:.4g} in steps {a.steps} to {end:.4g} in steps {b.steps}"


GROUP = re.compile(r"steps? (\d+)(?:-(\d+))? \(([^)]*)\)")


def outlier_groups(inp: DiagnosisInput, kind: str) -> list[tuple[int, int, str]]:
    """(first step, last step, detail) for each group in the 'slow' or 'loss' outlier line."""
    line = next((o for o in inp.outliers if o.startswith(kind)), None)
    if line is None:
        return []
    body = line.split(": ", 1)[1]
    return [(int(a), int(b or a), d) for a, b, d in GROUP.findall(body)]


def _near(groups: list[tuple[int, int, str]], step: int | None, slack: int = 3):
    """The group that starts at `step`, or within a few steps after it."""
    if step is None:
        return None
    return next((g for g in groups if step <= g[0] <= step + slack or g[0] <= step <= g[1]), None)


FLAG_STEP = re.compile(r"at step (\d+)")


def _flags_near(inp: DiagnosisInput, step: int | None, prefix: str = "", before: int = 1, after: int = 5) -> list[str]:
    """Detector flags about this failure: the right kind, and at or just after its onset."""
    out = []
    for f in inp.flags:
        m = FLAG_STEP.search(f)
        if f.startswith(prefix) and m and step is not None and step - before <= int(m.group(1)) <= step + after:
            out.append(f"the detector noted: {f}")
    return out


def _span(g: tuple[int, int, str]) -> str:
    return f"step {g[0]}" if g[0] == g[1] else f"steps {g[0]}-{g[1]}"


def _benign(inp: DiagnosisInput) -> list[str]:
    """Why the slow steps and loss blips of a healthy run are not faults."""
    out = []
    every = inp.config.get("checkpoint_every")
    slow = outlier_groups(inp, "slow")
    on_ckpt = [g for g in slow if isinstance(every, int) and g[0] == g[1] and g[0] % every == 0]
    if on_ckpt:
        steps = ", ".join(str(g[0]) for g in on_ckpt[:4])
        out.append(f"the slow steps at {steps} fall on checkpoints (checkpoint_every={every})")
    lone = [g for g in slow if g not in on_ckpt and g[0] == g[1]]
    if lone:
        out.append(f"{_span(lone[0])} ran slow ({lone[0][2]}) for a single step, then speed came back")
    blips = [g for g in outlier_groups(inp, "loss") if g[0] == g[1]]
    if blips:
        out.append(f"the loss jump at {_span(blips[0])} ({blips[0][2]}) lasts one step, so it is one messy batch")
    return out


def template(inp: DiagnosisInput, failure_class: FailureClass, onset_step: int | None) -> Diagnosis:
    """A grounded diagnosis for a window whose true class and onset are known."""
    lr_cfg = inp.config.get("lr")
    ev: list[str] = []
    strong = False
    cause = ""
    todo = ""

    if failure_class == "healthy":
        if trend := _loss_trend(inp):
            ev.append(trend)
        benign = _benign(inp)
        if not inp.flags and not benign:
            ev.append(f"the detector raised no flags over steps {inp.observed_steps}")
        elif inp.flags and not benign:
            ev.append(f"the only detector flag is not backed by the loss: {inp.flags[0]}")
        ev += benign[:2]
        if not any("rror" in line for line in inp.log_tail):
            ev.append(f"no errors in the log up to step {inp.observed_steps.split('-')[-1]}")
        strong = not inp.flags and not benign
        cause = "Training is progressing normally; loss is finite and nothing in the logs points to a fault."
        todo = "Keep the run going and check it again later."

    elif failure_class == "lr_spike":
        row = _first_row(inp.summary, lambda r: lr_cfg and (parse_cell(r.lr)[1] or 0) > lr_cfg * 1.5)
        if row:
            hi = parse_cell(row.lr)[1] or 0
            ev.append(f"lr reaches {hi:.4g} in steps {row.steps}, against a configured {lr_cfg}")
            cause = (
                f"The learning rate jumped to about {hi / lr_cfg:.0f}x its configured value, "
                "which destabilises the optimiser."
            )
            strong = True
        else:
            seen_at = onset_step
            if g := _near(outlier_groups(inp, "loss"), onset_step):
                ev.append(f"loss climbed over {_span(g)} ({g[2]}) and did not drop straight back")
                strong = g[1] > g[0]
                seen_at = g[0]
            elif row := next((r for r in inp.recent if r.steps == str(onset_step)), None):
                # Cut right at the onset: the loss has barely moved yet, but the gradient norm has.
                ev.append(f"at step {onset_step} the gradient norm is {row.grad_norm} with loss {row.loss}")
            ev += _flags_near(inp, onset_step, "gradient norm")[:1]
            if not _near(outlier_groups(inp, "slow"), onset_step, slack=1):
                ev.append(f"step time stayed normal around step {seen_at}, so the loader is not the cause")
            cause = (
                f"From step {onset_step} the loss and gradient norm rose together and stayed unsettled, which is what "
                "a learning rate set far too high does to the optimiser. The lr itself is not logged, so this is "
                "read from its effect."
            )
        ev += _flags_near(inp, onset_step, "loss")[:1]
        todo = (
            f"Roll back to {_rollback(inp, onset_step)} and relaunch with the configured lr, "
            "checking the schedule for the bug."
        )

    elif failure_class == "nan_loss":
        row = _first_row(inp.summary, lambda r: "nan" in r.loss or "inf" in r.loss or "non-finite" in r.loss)
        if row:
            ev.append(f"loss is {row.loss} in steps {row.steps}")
            strong = True
        ev += [f"the detector noted: {f}" for f in inp.flags if "became" in f][:1]
        cause = "The loss overflowed to Inf or NaN, and the bad gradients poisoned the weights."
        todo = (
            f"Roll back to {_rollback(inp, onset_step)} and relaunch with gradient clipping or loss scaling, "
            "and a lower lr if the overflow repeats."
        )

    elif failure_class == "data_stall":
        if line := _log(inp, "waiting for shard"):
            ev.append(f"log: {line}")
            strong = True
        every = inp.config.get("checkpoint_every")
        if g := _near(outlier_groups(inp, "slow"), onset_step, slack=0):
            if g[1] > g[0]:
                ev.append(f"{_span(g)} all ran slow ({g[2]}), several steps in a row")
            else:
                ev.append(f"step {g[0]} took {g[2]}, and it is not a checkpoint step (checkpoint_every={every})")
            strong = True
        else:
            slow = max(inp.summary, key=lambda r: parse_cell(r.step_ms)[1] or 0, default=None)
            if slow and (parse_cell(slow.step_ms)[1] or 0) > 0:
                ev.append(f"step time peaks at {parse_cell(slow.step_ms)[1]:.4g} ms in steps {slow.steps}")
        ev += _flags_near(inp, onset_step, "throughput", before=0, after=0)[:1]
        if inp.seconds_since_last_metric:
            ev.append(f"no metrics for {inp.seconds_since_last_metric:.0f} s")
        cause = "The data loader blocked waiting for input, so the step did no training while the clock ran."
        todo = "Check the data source and loader workers; the model state is fine, so no rollback is needed."

    elif failure_class == "oom":
        if line := _log(inp, "out of memory"):
            ev.append(f"log: {line}")
            strong = True
        if inp.exit_code is not None:
            ev.append(f"the job exited with code {inp.exit_code}")
        cause = "The process ran out of memory and died."
        todo = (
            f"Resume from {_rollback(inp, onset_step)} with a smaller batch_size or block_size, "
            "or move to a class with more memory."
        )

    elif failure_class == "bad_shard":
        rows = [r for r in inp.summary if parse_cell(r.loss)[0] is not None]
        peak_i = max(range(len(rows)), key=lambda i: parse_cell(rows[i].loss)[1] or 0, default=None)
        if g := _near(outlier_groups(inp, "loss"), onset_step, slack=0):
            ev.append(f"loss burst over {_span(g)} ({g[2]})")
            if g[1] > g[0]:
                strong = True
        elif peak_i is not None and peak_i > 0:
            before, peak = rows[peak_i - 1], rows[peak_i]
            ev.append(
                f"loss rose from {parse_cell(before.loss)[0]:.4g} in steps {before.steps} "
                f"to a peak of {parse_cell(peak.loss)[1]:.4g} in steps {peak.steps}"
            )
        lr_seen = [parse_cell(r.lr)[1] for r in inp.summary if parse_cell(r.lr)[1] is not None]
        if lr_seen and lr_cfg is not None and max(lr_seen) <= lr_cfg * 1.01:
            ev.append(f"lr stays at {inp.summary[0].lr}, so the optimiser settings did not change")
        near = _flags_near(inp, onset_step, before=0, after=3)
        ev += near[:1]
        strong = strong or bool(near)
        cause = (
            "A stretch of corrupt or garbage batches drove the loss up for several steps in a row, far more than "
            "one messy batch does, while the step time and settings stayed the same."
        )
        todo = f"Roll back to {_rollback(inp, onset_step)} and skip or fix the bad data before relaunching."

    elif failure_class == "preemption":
        if line := _log(inp, "termination notice"):
            ev.append(f"log: {line}")
            strong = True
        if inp.exit_code is not None:
            ev.append(f"the job exited with code {inp.exit_code} (SIGTERM)")
        if line := _log(inp, "saving a checkpoint"):
            ev.append(f"log: {line}")
        cause = (
            "The job was terminated from outside, as when a spot instance is reclaimed; "
            "it saved a checkpoint on the way out."
        )
        todo = "Relaunch from the newest checkpoint with the same config; nothing in the run itself needs fixing."

    if not ev:
        ev.append(f"observed steps {inp.observed_steps}")
    return Diagnosis(
        failure_class=failure_class,
        onset_step=None if failure_class == "healthy" else onset_step,
        evidence=ev[:4],
        root_cause=cause,
        action=ACTION_FOR[failure_class],
        recommended_action=todo,
        confidence=0.9 if strong else 0.7,
    )


def numbers(text: str) -> set[str]:
    return set(NUMBER.findall(text.lower()))


def grounded(evidence: Sequence[str], rendered_input: str) -> bool:
    """Every evidence line cites at least one number that appears in the input."""
    available = numbers(rendered_input)

    def norm(tok: str) -> set[str]:
        out = {tok}
        try:
            f = float(tok)
            if math.isfinite(f):
                out |= {f"{f:.4g}", f"{f:.3g}", f"{f:g}", str(int(f)) if f.is_integer() else tok}
        except ValueError:
            pass
        return out

    return all(any(norm(t) & available for t in numbers(e)) for e in evidence)
