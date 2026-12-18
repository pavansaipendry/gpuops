"""The Hugging Face Trainer and Lightning callbacks, driving tiny CPU training runs against a real
ingest server. Each run takes a few seconds."""

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402
from gpuops_reporter import Reporter  # noqa: E402

from gpuops.models import RunStatus  # noqa: E402

pytestmark = pytest.mark.torch

FAST = {"flush_seconds": 0.05, "timeout": 5.0, "retries": 2, "catch_signals": False}


class Regression(torch.nn.Module):
    """y = 3x + 1 with a little noise: enough to make a falling loss."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(4, 1)

    def forward(self, x, labels=None):
        out = self.linear(x)
        loss = torch.nn.functional.mse_loss(out, labels) if labels is not None else None
        return {"loss": loss, "logits": out}


def examples(n: int = 256) -> list[dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(n, 4, generator=gen)
    y = x.sum(dim=1, keepdim=True) * 3 + 1
    return [{"x": x[i], "labels": y[i]} for i in range(n)]


@pytest.fixture
def registered(app, ingest_server):
    return app.service.register_external("tiny-cpu-run")


def reporter_for(reg) -> Reporter:
    return Reporter(reg.ingest_url, reg.run.id, reg.ingest_token, **FAST)


def steps(app, run_id: str, key: str) -> list[int]:
    points, _ = app.store.metric_series(run_id, key)
    return [p.step for p in points]


# -- Hugging Face Trainer ------------------------------------------------------------------


def hf_trainer(tmp_path, callback, **overrides):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    kwargs = {
        "output_dir": str(tmp_path / "out"),
        "max_steps": 20,
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 2,
        "learning_rate": 1e-2,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "logging_steps": 2,
        "save_strategy": "steps",
        "save_steps": 10,
        "report_to": [],
        "use_cpu": True,
        "disable_tqdm": True,
    }
    args = transformers.TrainingArguments(**{**kwargs, **overrides})
    return transformers.Trainer(model=Regression(), args=args, train_dataset=examples(), callbacks=[callback])


def test_hugging_face_trainer_run_is_reported(app, registered, tmp_path):
    from gpuops_reporter.hf import GpuopsCallback

    hf_trainer(tmp_path, GpuopsCallback(reporter_for(registered))).train()

    run_id = registered.run.id
    run = app.service.get(run_id)
    assert run.status == RunStatus.SUCCEEDED
    ext = run.external
    assert (ext.lr, ext.batch_size, ext.max_steps, ext.grad_clip, ext.checkpoint_every) == (1e-2, 16, 20, 1.0, 10)
    assert ext.weight_decay == 0.01 and ext.framework == "transformers"
    assert steps(app, run_id, "loss") == list(range(2, 21, 2))
    assert {"loss", "grad_norm", "lr", "step_time"} <= set(app.store.metric_keys(run_id))
    assert "train_runtime" not in app.store.metric_keys(run_id)  # the end-of-run summary is not a step
    ckpts = app.service.checkpoints(run_id).checkpoints
    assert [c.step for c in ckpts] == [10, 20]
    assert ckpts[0].uri == str((tmp_path / "out" / "checkpoint-10").resolve())
    assert ckpts[0].size_bytes > 0 and ckpts[0].loss is not None
    assert app.service.detect(run_id).healthy


def test_hugging_face_trainer_stops_when_the_run_is_cancelled(app, registered, tmp_path):
    from gpuops_reporter.hf import GpuopsCallback
    from transformers import TrainerCallback

    callback = GpuopsCallback(reporter_for(registered))
    cancelled = {"done": False}

    class CancelAtStepFive(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == 5 and not cancelled["done"]:
                cancelled["done"] = True
                app.service.cancel(registered.run.id)
                callback.reporter._remote_status = "cancelled"  # what the next ingest response would say

    trainer = hf_trainer(tmp_path, CancelAtStepFive(), max_steps=200)
    trainer.add_callback(callback)
    trainer.train()

    assert trainer.state.global_step == 5
    run_id = registered.run.id
    assert app.service.get(run_id).status == RunStatus.CANCELLED
    assert "stopping at step 5: the run was cancelled in gpuops" in app.service.logs(run_id).lines


# -- PyTorch Lightning -----------------------------------------------------------------------


def lightning_module(fail_at: int | None = None):
    pl = pytest.importorskip("lightning.pytorch")

    class Module(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.save_hyperparameters({"batch_size": 8})
            self.model = Regression()

        def training_step(self, batch, batch_idx):
            if fail_at is not None and self.global_step == fail_at:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            loss = self.model(batch["x"], batch["labels"])["loss"]
            self.log("train_loss", loss)
            return loss

        def configure_optimizers(self):
            return torch.optim.AdamW(self.parameters(), lr=1e-2, weight_decay=0.05)

        def train_dataloader(self):
            return torch.utils.data.DataLoader(examples(), batch_size=8)

    return pl, Module()


def lightning_trainer(pl, tmp_path, callback, **overrides):
    checkpoints = pl.callbacks.ModelCheckpoint(
        dirpath=str(tmp_path / "ckpt"), every_n_train_steps=10, save_top_k=-1, save_last=False
    )
    return pl.Trainer(
        accelerator="cpu",
        max_steps=20,
        log_every_n_steps=2,
        accumulate_grad_batches=2,
        gradient_clip_val=1.0,
        callbacks=[checkpoints, callback],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(tmp_path),
        **overrides,
    )


def test_lightning_run_is_reported(app, registered, tmp_path):
    pl, module = lightning_module()
    from gpuops_reporter.lightning import GpuopsCallback

    lightning_trainer(pl, tmp_path, GpuopsCallback(reporter_for(registered))).fit(module)

    run_id = registered.run.id
    run = app.service.get(run_id)
    assert run.status == RunStatus.SUCCEEDED
    ext = run.external
    assert (ext.lr, ext.batch_size, ext.max_steps, ext.grad_clip, ext.checkpoint_every) == (1e-2, 16, 20, 1.0, 10)
    assert ext.weight_decay == 0.05 and ext.framework == "lightning"
    assert steps(app, run_id, "loss") == list(range(2, 21, 2))
    assert steps(app, run_id, "grad_norm") == list(range(2, 21, 2))
    assert steps(app, run_id, "lr") == list(range(2, 21, 2))
    ckpts = app.service.checkpoints(run_id).checkpoints
    assert [c.step for c in ckpts] == [10, 20]
    assert all(c.uri.endswith(".ckpt") and c.size_bytes > 0 for c in ckpts)
    assert app.service.detect(run_id).healthy


def test_lightning_crash_is_reported_and_diagnosed(app, registered, tmp_path):
    pl, module = lightning_module(fail_at=7)
    from gpuops_reporter.lightning import GpuopsCallback

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        lightning_trainer(pl, tmp_path, GpuopsCallback(reporter_for(registered))).fit(module)

    run_id = registered.run.id
    run = app.service.get(run_id)
    assert run.status == RunStatus.FAILED and run.exit_code == 1
    assert app.service.logs(run_id).lines[-1] == "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB"
    assert app.service.diagnose(run_id).diagnosis.failure_class == "oom"
