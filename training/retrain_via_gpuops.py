"""Retrain the diagnoser through gpuops itself: one command, from your own terminal.

    pip install ".[modal]"                  # once, after a pull
    modal deploy training/modal_app.py      # once, and again after changing training code
    python training/retrain_via_gpuops.py --smoke   # optional: the tiny CPU job on Modal, under a cent
    python training/retrain_via_gpuops.py   # price it, ask you, launch, follow it to the end

This is gpuops dogfooding its own Phase 4. The script starts `gpuops serve` with
the Modal backend, connects to it as an MCP client (the same way Claude Code
would) and then only uses gpuops' tools: estimate_cost for the price,
retrain_diagnoser to launch, which asks you before it spends anything, then
get_run and the run's log resource to follow it. The budget ledger holds the
worst case while it runs, and the run is stopped at its time cap.

Ctrl-C cancels the run, so nothing more is billed. The run is kept in your
gpuops database (.gpuops/gpuops.db), so `gpuops serve` can show its metrics
afterwards with query_metrics and detect_anomalies.

Needs the Modal CLI signed in (`modal setup`) and the `huggingface` secret
from training/modal_app.py's setup notes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import anyio

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

TERMINAL = {"succeeded", "failed", "cancelled"}
SERVE = "import signal; signal.signal(signal.SIGINT, signal.SIG_IGN); from gpuops.cli import main; main(['serve'])"
SMOKE_CONFIG = {"max_steps": 200, "checkpoint_every": 100}
RATIONALES = REPO / "data" / "diagnosis" / "teacher" / "rationales.jsonl"


def server_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """`gpuops serve` with the Modal backend. Checkpoint paths must live on the Modal volume."""
    env = dict(os.environ if base is None else base)
    env.setdefault("PYTHONPATH", str(REPO / "src"))
    env |= {"GPUOPS_BACKEND": "modal", "GPUOPS_ARTIFACT_ROOT": "/vol/gpuops"}
    return env


def finetune_args(args: argparse.Namespace) -> dict[str, Any]:
    ft: dict[str, Any] = {"epochs": args.epochs, "lr": args.lr, "rank": args.rank}
    if args.no_export:
        ft["export_gguf"] = False
    return ft


def money(usd: float) -> str:
    return f"${usd:.2f}"


def print_estimate(est: dict[str, Any]) -> None:
    print(f"\n{est['resource_class']}: {money(est['hourly_usd'])} an hour while it runs")
    print(f"expected: about {est['estimated_seconds'] / 60:.0f} minutes, {money(est['estimated_usd'])}")
    print(f"most it can cost: {money(est['max_usd'])} (stopped at {est['max_seconds'] / 60:.0f} minutes)")
    if est.get("budget_remaining_usd") is not None:
        print(f"your gpuops budget left: {money(est['budget_remaining_usd'])}")
    if est.get("within_budget") is False:
        print("That is more than your gpuops budget allows, so gpuops will refuse it.")


def result_line(lines: list[str]) -> dict[str, Any] | None:
    for line in reversed(lines):
        if line.startswith("GPUOPS_RESULT "):
            try:
                return json.loads(line.removeprefix("GPUOPS_RESULT "))
            except ValueError:
                return None
    return None


VOLUME_RATIONALES = "/data/teacher/rationales.jsonl"


def sync_rationales() -> None:
    """Make the volume's teacher rationales match your checkout, as the fine-tune in modal_app.py does.

    The job reads them from the volume if they are there. Rationales written for older windows must not
    outlive them, so without a local file the volume copy is removed and the job trains on template text.
    """
    import modal

    vol = modal.Volume.from_name("gpuops-train", create_if_missing=True)
    if RATIONALES.exists():
        with vol.batch_upload(force=True) as batch:
            batch.put_file(str(RATIONALES), VOLUME_RATIONALES)
        print("uploaded your teacher rationales to the gpuops-train volume")
        return
    try:
        vol.remove_file(VOLUME_RATIONALES)
        print("removed old teacher rationales from the volume; this run trains on template text")
    except Exception:  # not there, which is the usual case
        pass


def make_asker(yes: bool):
    async def on_elicit(_ctx: Any, params: Any) -> Any:
        from mcp_types import ElicitResult

        print("\n" + params.message)
        if yes:
            print("--yes given: approved")
            return ElicitResult(action="accept", content={"approve": True})
        answer = await anyio.to_thread.run_sync(lambda: input("Start it? [y/N] "))
        return ElicitResult(action="accept", content={"approve": answer.strip().lower() in ("y", "yes")})

    return on_elicit


async def follow(c: Any, run_id: str, poll_s: float) -> tuple[dict[str, Any], list[str]]:
    """Print the run's log and status changes until it ends. Ctrl-C cancels the run."""
    since, lines, status = 0, [], ""
    try:
        while True:
            page = json.loads((await c.read_resource(f"run://{run_id}/logs?since={since}&limit=500")).contents[0].text)
            for line in page["lines"]:
                print("  " + line)
            lines += page["lines"]
            since = page["next_since"]
            current = (await c.call_tool("get_run", {"run_id": run_id})).structured_content
            if current["status"] != status:
                status = current["status"]
                note = f": {current['message']}" if current.get("message") else ""
                print(f"[{time.strftime('%H:%M:%S')}] {status}{note}")
            if status in TERMINAL and (page["eof"] or not page["lines"]):
                return current, lines
            await anyio.sleep(poll_s)
    except (KeyboardInterrupt, anyio.get_cancelled_exc_class()):
        with anyio.CancelScope(shield=True):
            await c.call_tool("cancel_run", {"run_id": run_id})
        print(f"\ncancelled run {run_id}; nothing more is billed")
        raise


def summary(run: dict[str, Any], est: dict[str, Any]) -> None:
    took = (run.get("finished_at") or time.time()) - (run.get("started_at") or time.time())
    cost = money(took * est["hourly_usd"] / 3600)
    print(f"\n{run['id']}: {run['status']} after {took / 60:.1f} minutes, about {cost}")


async def run(args: argparse.Namespace) -> int:
    from mcp import Client, StdioServerParameters

    # The server ignores Ctrl-C (the terminal sends it to both processes), so it is still there to
    # cancel the run when you press it; it exits when this script closes its stdin.
    params = StdioServerParameters(command=sys.executable, args=["-c", SERVE], env=server_env(), cwd=str(REPO))
    ft = finetune_args(args)
    async with Client(params, elicitation_callback=make_asker(args.yes), read_timeout_seconds=600) as c:
        if args.smoke:
            # The tiny GPT job on one Modal CPU core: checks deploy, logs, metrics and checkpoints for
            # a fraction of a cent before you spend dollars on GPUs.
            launch = {"name": "modal smoke test", "resource_class": "modal-cpu", "config": SMOKE_CONFIG}
            est = (
                await c.call_tool("estimate_cost", {"resource_class": "modal-cpu", "config": SMOKE_CONFIG})
            ).structured_content
            tool = "launch_run"
        else:
            launch = {"name": args.name, "finetune": ft, "resource_class": args.resource_class}
            est = (
                await c.call_tool("estimate_cost", {"resource_class": args.resource_class, "finetune": ft})
            ).structured_content
            tool = "retrain_diagnoser"
        print_estimate(est)
        if args.estimate_only:
            return 0
        if not args.smoke:
            sync_rationales()
        launched = await c.call_tool(tool, launch)
        if launched.is_error:
            print("\n" + launched.content[0].text)
            return 1
        run_id = launched.structured_content["id"]
        print(f"\nrun {run_id} launched on Modal. Ctrl-C stops it.")
        final, lines = await follow(c, run_id, args.poll)
        summary(final, est)
        if args.smoke:
            ckpts = json.loads((await c.read_resource(f"run://{run_id}/checkpoints")).contents[0].text)
            print(f"last step {final.get('last_step')}, {len(ckpts['checkpoints'])} checkpoints on the volume")
            return 0 if final["status"] == "succeeded" else 1
        result = result_line(lines)
        if final["status"] != "succeeded" or result is None:
            return 1
        out = REPO / "training" / "results" / f"{run_id}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n")
        s = result["score"]
        print(f"test accuracy {s.get('accuracy')}, macro-F1 {s.get('macro_f1')}, valid JSON {s.get('valid')}")
        print(f"saved {out.relative_to(REPO)}")
        if result.get("gguf"):
            rel = Path(result["gguf"]).relative_to("/vol")
            print(f"get the model: modal volume get gpuops-train {rel} deploy/ollama/gpuops-diagnose-q8_0.gguf")
        return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="diagnoser retrain")
    p.add_argument("--resource-class", default="modal-l4x4", help="modal-l4x4 (fastest), modal-l4 or modal-t4")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--no-export", action="store_true", help="skip the GGUF export")
    p.add_argument("--estimate-only", action="store_true", help="print the price and stop")
    p.add_argument("--smoke", action="store_true", help="a tiny CPU run on Modal instead, under a cent")
    p.add_argument("--yes", action="store_true", help="approve the spend without asking")
    p.add_argument("--poll", type=float, default=10.0, help="seconds between checks")
    args = p.parse_args(argv)
    try:
        return anyio.run(run, args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
