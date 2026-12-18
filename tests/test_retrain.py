"""Phase 4: retraining the diagnoser through gpuops' own tools, priced, approved and capped."""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
from mcp import Client

from gpuops.budget import MODAL_CLASSES, estimate_finetune, load_price_book
from gpuops.config import Settings
from gpuops.diagnose.chat_date import PROMPT_DATE, pin_chat_date
from gpuops.models import FinetuneConfig
from gpuops.server import App
from gpuops.service import ServiceError

from .conftest import PRICE_BOOK, FakeBackend, free_port
from .test_mcp_auth import answering

pytestmark = pytest.mark.anyio

REPO = Path(__file__).resolve().parents[1]
L4X4 = next(rc for rc in MODAL_CLASSES if rc.name == "modal-l4x4")
FT_CLASS = {
    "name": "gpu-ft",
    "hourly_usd": L4X4.hourly_usd,
    "effective_flops": L4X4.effective_flops,
    "backends": ["fake"],
    "gpus": 4,
    "accelerator": "L4:4",
    "description": "a retrain class for tests, priced like 4 x L4 on Modal",
}


@dataclass
class FinetuneFake(FakeBackend):
    can_finetune: bool = True


@pytest.fixture
def ft_backend() -> FinetuneFake:
    return FinetuneFake()


@pytest.fixture
def ft_app(tmp_path: Path, db, ft_backend: FinetuneFake) -> App:
    book = tmp_path / "prices.json"
    book.write_text(json.dumps([*PRICE_BOOK, FT_CLASS]))
    port = free_port()
    settings = Settings(
        price_book=str(book),
        database_url=f"sqlite:///{tmp_path / 'gpuops.db'}",
        artifact_root=str(tmp_path / "artifacts"),
        ingest_url=f"http://127.0.0.1:{port}",
        ingest_port=port,
        ingest_secret="test-secret",
    )
    return App(settings, backend=ft_backend, db=db)


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "training" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# -- prices ------------------------------------------------------------------------------------


def test_modal_classes_are_in_the_default_price_book():
    book = load_price_book(None)
    for name in ("modal-cpu", "modal-t4", "modal-l4", "modal-l4x4"):
        assert book[name].backends == ["modal"]
    assert book["modal-l4x4"].accelerator == "L4:4" and book["modal-cpu"].accelerator is None


def test_retrain_estimate_matches_the_measured_run():
    # Round 2 took 21.8 minutes on 4 x L4 for 2 epochs, without the GGUF export.
    est = estimate_finetune(FinetuneConfig(export_gguf=False), L4X4)
    assert 18 * 60 < est.estimated_seconds < 32 * 60
    full = estimate_finetune(FinetuneConfig(), L4X4)
    assert full.estimated_seconds > est.estimated_seconds
    assert full.max_usd < 5.0  # fits the default budget
    assert full.needs_approval
    longer = estimate_finetune(FinetuneConfig(epochs=4), L4X4)
    assert longer.max_usd > full.max_usd


def test_retrain_needs_a_gpu_class():
    cpu = load_price_book(None)["modal-cpu"]
    with pytest.raises(ValueError, match="GPU"):
        estimate_finetune(FinetuneConfig(), cpu)


def test_finetune_settings_are_bounded():
    with pytest.raises(ValueError):
        FinetuneConfig(epochs=10)
    with pytest.raises(ValueError):
        FinetuneConfig(base_model="https://evil.example/x; rm -rf /")


# -- the service -------------------------------------------------------------------------------


def test_launch_finetune_runs_the_retrain_job(ft_app: App, ft_backend: FinetuneFake):
    svc = ft_app.service
    ft = FinetuneConfig(epochs=1.5, lr=1e-4, rank=8, export_gguf=False)
    est = svc.estimate(None, "gpu-ft", finetune=ft)
    run = svc.launch_finetune("retrain", ft, resource_class="gpu-ft", approved_usd=est.max_usd)
    assert run.finetune == ft and run.max_usd == est.max_usd
    [job] = ft_backend.submitted
    assert job.argv[:3] == ["{python}", "-u", "training/retrain_job.py"]
    args = dict(zip(job.argv[3::2], job.argv[4::2], strict=False))
    assert args["--run-id"] == run.id and args["--epochs"] == "1.5" and args["--rank"] == "8"
    assert "--no-export" in job.argv
    assert (job.gpus, job.accelerator) == (4, "L4:4")
    assert job.max_seconds == pytest.approx(est.max_seconds)
    assert job.env["GPUOPS_INGEST_TOKEN"]
    # The finetune settings survive a round trip through the database.
    assert svc.store.get_run(run.id).finetune == ft


def test_launch_finetune_needs_approval(ft_app: App):
    with pytest.raises(Exception, match="approved"):
        ft_app.service.launch_finetune("retrain", resource_class="gpu-ft")


def test_launch_finetune_needs_a_capable_backend(app: App):
    with pytest.raises(ServiceError, match="GPUOPS_BACKEND=modal"):
        app.service.launch_finetune("retrain", resource_class="gpu-test", approved_usd=100)


def test_a_retrain_cannot_be_rolled_back(ft_app: App):
    svc = ft_app.service
    est = svc.estimate(None, "gpu-ft", finetune=FinetuneConfig())
    run = svc.launch_finetune("retrain", resource_class="gpu-ft", approved_usd=est.max_usd)
    with pytest.raises(ServiceError, match="no checkpoints"):
        svc.rollback_plan(run.id, None, None)
    with pytest.raises(ServiceError, match="no checkpoints"):
        svc.rollback(run.id, None, None, True)


# -- over MCP ----------------------------------------------------------------------------------


async def test_retrain_tool_asks_before_it_spends(ft_app: App, ft_backend: FinetuneFake):
    asked: list[str] = []
    args = {"name": "retrain", "resource_class": "gpu-ft", "finetune": {"epochs": 2}}
    async with Client(ft_app.mcp, elicitation_callback=answering(True, asked)) as c:
        est = await c.call_tool("estimate_cost", {"resource_class": "gpu-ft", "finetune": {"epochs": 2}})
        result = await c.call_tool("retrain_diagnoser", args)
    assert not result.is_error, result.content
    max_usd = est.structured_content["max_usd"]
    assert len(asked) == 1 and f"${max_usd:,.2f}" in asked[0]
    assert result.structured_content["finetune"]["epochs"] == 2
    assert len(ft_backend.submitted) == 1


async def test_declining_the_retrain_starts_nothing(ft_app: App, ft_backend: FinetuneFake):
    async with Client(ft_app.mcp, elicitation_callback=answering(False)) as c:
        result = await c.call_tool("retrain_diagnoser", {"name": "retrain", "resource_class": "gpu-ft"})
    assert result.is_error and "did not approve" in result.content[0].text
    assert ft_backend.submitted == []


async def test_estimate_cost_prices_a_retrain(ft_app: App):
    async with Client(ft_app.mcp) as c:
        plain = (await c.call_tool("estimate_cost", {"resource_class": "gpu-ft"})).structured_content
        retrain = (await c.call_tool("estimate_cost", {"resource_class": "gpu-ft", "finetune": {}})).structured_content
    assert retrain["params"] == 3_210_000_000
    assert retrain["estimated_seconds"] > plain["estimated_seconds"]


# -- one fixed date in every prompt ------------------------------------------------------------

LLAMA_LIKE = (
    "{%- if not date_string is defined %}{%- if strftime_now is defined %}"
    '{%- set date_string = strftime_now("%d %b %Y") %}{%- else %}{%- set date_string = "26 Jul 2024" %}'
    "{%- endif %}{%- endif %}Today Date: {{ date_string }}|{{ messages[0].content }}"
)


@dataclass
class Tok:
    chat_template: str | None


def test_pin_is_idempotent_and_repinnable():
    tok = Tok(LLAMA_LIKE)
    assert pin_chat_date(tok)
    assert not pin_chat_date(tok)
    assert pin_chat_date(tok, "1 Jan 2027")
    assert tok.chat_template.count('set date_string = "1 Jan 2027"') == 1
    assert PROMPT_DATE not in tok.chat_template.split("\n", 1)[0]


def test_templates_without_a_date_are_left_alone():
    tok = Tok("{{ messages[0].content }}")
    assert not pin_chat_date(tok)
    assert tok.chat_template == "{{ messages[0].content }}"
    assert not pin_chat_date(Tok(None))
    with pytest.raises(ValueError):
        pin_chat_date(Tok(LLAMA_LIKE), '1 Jan"%}{{ x }}')


def test_pinned_template_renders_the_fixed_date_not_today():
    jinja2 = pytest.importorskip("jinja2")
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    tok = Tok(LLAMA_LIKE)
    pin_chat_date(tok)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, undefined=jinja2.StrictUndefined)
    text = env.from_string(tok.chat_template).render(
        messages=[{"content": "hi"}], strftime_now=lambda _fmt: "18 Dec 2026"
    )
    assert text == f"Today Date: {PROMPT_DATE}|hi"


def test_the_ollama_modelfile_uses_the_same_date():
    modelfile = (REPO / "deploy" / "ollama" / "Modelfile").read_text()
    assert f"Today Date: {PROMPT_DATE}" in modelfile


# -- the job and the one command ---------------------------------------------------------------


def test_trainer_logs_become_gpuops_metrics():
    sft = load_script("sft")
    logs = {"loss": 1.25, "grad_norm": 0.5, "learning_rate": 2e-4, "epoch": 0.4, "eval_loss": "n/a"}
    assert sft.ingest_metrics(logs, 2.0, 1000.0) == {
        "loss": 1.25,
        "grad_norm": 0.5,
        "lr": 2e-4,
        "step_time": 2.0,
        "tokens_per_sec": 500.0,
    }
    assert sft.ingest_metrics({"eval_loss": 0.9}, 2.0, 1000.0) == {"eval_loss": 0.9}
    assert sft.ingest_reporter(1) is None  # only rank 0 reports


def test_retrain_job_helpers(tmp_path: Path):
    job = load_script("retrain_job")
    assert job.score_metrics({"accuracy": 0.9, "macro_f1": 0.8, "valid": 1.0, "per_class": {}}) == {
        "test_accuracy": 0.9,
        "test_macro_f1": 0.8,
        "test_valid": 1.0,
    }
    assert job.last_step(tmp_path, 1000, 2.0) == 125
    state = tmp_path / "checkpoints" / "checkpoint-99" / "trainer_state.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"global_step": 99}))
    assert job.last_step(tmp_path, 1000, 2.0) == 99
    assert job.base_dir(Path("/vol"), "meta-llama/Llama-3.2-3B-Instruct") == Path(
        "/vol/models/meta-llama--Llama-3.2-3B-Instruct"
    )


def test_retrain_command_helpers():
    script = load_script("retrain_via_gpuops")
    env = script.server_env({"PATH": "/bin", "GPUOPS_BACKEND": "local"})
    assert env["GPUOPS_BACKEND"] == "modal" and env["GPUOPS_ARTIFACT_ROOT"] == "/vol/gpuops"
    assert env["PATH"] == "/bin"
    lines = ["== 5/5", 'GPUOPS_RESULT {"run": "r1", "score": {"accuracy": 0.9}}', "done"]
    assert script.result_line(lines)["run"] == "r1"
    assert script.result_line(["GPUOPS_RESULT {broken"]) is None
    args = script.main.__globals__["argparse"].Namespace(epochs=2.0, lr=2e-4, rank=16, no_export=True)
    assert script.finetune_args(args) == {"epochs": 2.0, "lr": 2e-4, "rank": 16, "export_gguf": False}


def test_retrain_trains_the_ungated_base_already_in_the_volume():
    # Rounds 1 and 2 trained on this copy, so it is in the volume; meta-llama's repo is gated.
    assert FinetuneConfig().base_model == "unsloth/Llama-3.2-3B-Instruct"
    job = load_script("retrain_job")
    assert job.parse_args(["--run-id", "r1"]).model == FinetuneConfig().base_model


class FakeVolume:
    def __init__(self, files: set[str]):
        self.files = files

    def batch_upload(self, force: bool = False):
        vol = self

        class Batch:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def put_file(self, local: str, remote: str):
                vol.files.add(remote)

        return Batch()

    def remove_file(self, path: str, recursive: bool = False):
        if path not in self.files:
            raise FileNotFoundError(path)
        self.files.discard(path)


@pytest.mark.parametrize("local", [True, False])
def test_volume_rationales_follow_the_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local: bool):
    modal = pytest.importorskip("modal")
    script = load_script("retrain_via_gpuops")
    vol = FakeVolume({script.VOLUME_RATIONALES})
    monkeypatch.setattr(modal.Volume, "from_name", staticmethod(lambda *a, **k: vol))
    rationales = tmp_path / "rationales.jsonl"
    if local:
        rationales.write_text("{}\n")
    monkeypatch.setitem(script.sync_rationales.__globals__, "RATIONALES", rationales)
    script.sync_rationales()
    assert (script.VOLUME_RATIONALES in vol.files) is local
    script.sync_rationales()  # nothing left to remove is fine
