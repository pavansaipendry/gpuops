"""Typed shapes shared by the store, the service and the MCP tools.

Tool outputs are these models, so every tool publishes an outputSchema.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in (RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED)


FaultKind = Literal["lr_spike", "nan", "stall", "oom", "bad_shard", "preemption"]


class FaultSpec(BaseModel):
    """A failure to inject into a run. The injected fault is the run's ground-truth label."""

    kind: FaultKind
    at_step: int = Field(ge=1, description="Training step at which the fault starts.")
    factor: float = Field(default=50.0, description="lr_spike: multiply the LR by this.")
    duration_steps: int = Field(default=20, ge=1, description="bad_shard: how many steps get garbage data.")
    seconds: float = Field(default=30.0, ge=0, description="stall: how long the data loader hangs.")


class TrainConfig(BaseModel):
    """Hyperparameters for the built-in char-level GPT job."""

    max_steps: int = Field(default=300, ge=1, le=1_000_000)
    batch_size: int = Field(default=16, ge=1, le=4096)
    block_size: int = Field(default=64, ge=8, le=4096)
    n_layer: int = Field(default=2, ge=1, le=48)
    n_head: int = Field(default=2, ge=1, le=64)
    n_embd: int = Field(default=64, ge=8, le=4096)
    lr: float = Field(default=3e-3, gt=0, le=10)
    weight_decay: float = Field(default=0.0, ge=0)
    grad_clip: float | None = Field(default=None, gt=0)
    seed: int = 1337
    checkpoint_every: int = Field(default=50, ge=1)
    log_every: int = Field(default=1, ge=1)
    flush_every: int = Field(default=10, ge=1, description="Send metrics to the ingest API every N steps.")
    corpus_chars: int = Field(default=200_000, ge=1000)
    # Harmless noise a real cluster adds, all off by default. The diagnosis dataset turns it
    # on so healthy runs carry the same kind of blips that faults do.
    ckpt_pause_s: float = Field(default=0.0, ge=0, le=60, description="Extra wait on checkpoint steps.")
    hiccup_prob: float = Field(default=0.0, ge=0, le=1, description="Chance per step of a short random wait.")
    hiccup_max_s: float = Field(default=0.0, ge=0, le=60)
    hard_batch_prob: float = Field(default=0.0, ge=0, le=1, description="Chance per step of a partly messy batch.")
    hard_batch_frac: float = Field(default=0.2, gt=0, le=1)


# The ungated copy of Meta's Llama 3.2 3B Instruct weights that rounds 1 and 2 trained on; it is already
# in the gpuops-train volume, and the meta-llama repo needs an approved license on the token.
DEFAULT_DIAGNOSER_BASE = "unsloth/Llama-3.2-3B-Instruct"


class FinetuneConfig(BaseModel):
    """A retrain of the gpuops diagnostician: QLoRA on the committed diagnosis windows,
    data-parallel across the class's GPUs, then merge, score on the test windows and GGUF export."""

    epochs: float = Field(default=2.0, gt=0, le=4)
    lr: float = Field(default=2e-4, gt=0, le=1e-2)
    rank: int = Field(default=16, ge=4, le=64, description="LoRA rank.")
    base_model: str = Field(
        default=DEFAULT_DIAGNOSER_BASE,
        max_length=200,
        pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$",
        description="Hugging Face model id. Must already be in the Modal volume or downloadable with your token.",
    )
    export_gguf: bool = Field(default=True, description="Convert the merged model to GGUF for Ollama.")


EXTERNAL_BACKEND = "external"
"""The `backend` of a run gpuops did not launch: it trains wherever its owner runs it and reports in."""


class ExternalRunConfig(BaseModel):
    """What gpuops knows about the hyperparameters of a run it did not launch.

    Every field is optional because the reporter fills in what the framework exposes. Only these
    numbers reach the diagnostician; the run's name never does.
    """

    model_config = ConfigDict(extra="forbid")

    lr: float | None = Field(default=None, gt=0, description="Peak learning rate.")
    batch_size: int | None = Field(default=None, ge=1, description="Global batch size, in examples.")
    max_steps: int | None = Field(default=None, ge=1, description="Optimizer steps the run plans to take.")
    grad_clip: float | None = Field(default=None, gt=0, description="Gradient norm clip, if any.")
    weight_decay: float | None = Field(default=None, ge=0)
    checkpoint_every: int | None = Field(default=None, ge=1, description="Steps between checkpoints.")
    framework: str | None = Field(default=None, max_length=40, description="e.g. 'transformers', 'lightning'.")

    def merged(self, other: ExternalRunConfig) -> ExternalRunConfig:
        """This config with every field `other` sets taken from `other`."""
        return self.model_copy(update=other.model_dump(exclude_none=True))

    def for_diagnosis(self) -> dict[str, Any]:
        """The hyperparameters the diagnostician reads, in the keys it was trained on."""
        return self.model_dump(exclude_none=True, exclude={"framework"})


class Run(BaseModel):
    id: str
    name: str
    status: RunStatus
    backend: str
    config: TrainConfig
    fault: FaultSpec | None = None
    parent_run_id: str | None = None
    resume_checkpoint_id: str | None = None
    exit_code: int | None = None
    message: str | None = None
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    last_metric_at: float | None = None
    last_step: int | None = Field(default=None, description="Highest step that reported a metric.")
    last_loss: float | str | None = None
    owner: str = Field(default="local", description="Who launched the run.")
    team: str | None = None
    resource_class: str = "cpu"
    estimate_usd: float = Field(default=0.0, description="Expected cost when the run was launched.")
    max_usd: float = Field(default=0.0, description="Most the run can cost before its time cap stops it.")
    max_seconds: float | None = Field(default=None, description="Time cap; the run is stopped after this.")
    approved_usd: float | None = Field(default=None, description="Amount the user approved, if approval was asked.")
    finetune: FinetuneConfig | None = Field(
        default=None, description="Set when the run retrains the diagnostician; `config` is unused then."
    )
    external: ExternalRunConfig | None = Field(
        default=None,
        description="Set when the run trains outside gpuops and reports in; `config` is unused then.",
    )


class ExternalRun(BaseModel):
    """A run registered for a training job that gpuops does not launch. Give the job these three values
    (the `env` block is ready to export); the token lets it report to this run and nothing else."""

    run: Run
    ingest_url: str = Field(description="Where the job sends metrics, logs and status.")
    ingest_token: str = Field(description="Bearer token for this run only. Treat it like a password.")
    env: dict[str, str] = Field(description="GPUOPS_RUN_ID, GPUOPS_INGEST_URL and GPUOPS_INGEST_TOKEN.")


class RunList(BaseModel):
    runs: list[Run]


class Checkpoint(BaseModel):
    id: str
    run_id: str
    step: int
    loss: float | str | None = None
    uri: str
    sha256: str
    size_bytes: int
    created_at: float


class CheckpointList(BaseModel):
    run_id: str
    checkpoints: list[Checkpoint]
    lineage: list[str] = Field(description="This run's ancestors, oldest first, ending with the run itself.")


def encode_value(value: float | None) -> float | str | None:
    """JSON has no NaN or Infinity, so non-finite values travel as strings."""
    if value is None or math.isfinite(value):
        return value
    if math.isnan(value):
        return "nan"
    return "inf" if value > 0 else "-inf"


def decode_value(value: float | str | None) -> float | None:
    if value is None or isinstance(value, float | int):
        return None if value is None else float(value)
    return float(value)


class MetricPoint(BaseModel):
    step: int
    value: float | str = Field(description="A number, or 'nan' / 'inf' / '-inf'.")


class MetricSeries(BaseModel):
    run_id: str
    key: str
    points: list[MetricPoint]
    next_since: int | None = Field(default=None, description="Pass as `since` to read the next page.")


class MetricsQuery(BaseModel):
    run_id: str
    series: list[MetricSeries]
    keys_available: list[str]


AnomalyKind = Literal["non_finite", "loss_spike", "loss_divergence", "grad_norm_spike", "throughput_drop", "stalled"]


class Anomaly(BaseModel):
    kind: AnomalyKind
    metric: str
    step: int | None
    value: float | str | None = None
    baseline: float | None = Field(default=None, description="Rolling median before the anomaly.")
    zscore: float | None = None
    severity: Literal["warning", "critical"]
    message: str


class DetectionReport(BaseModel):
    run_id: str
    status: RunStatus
    healthy: bool
    first_bad_step: int | None
    anomalies: list[Anomaly]
    last_healthy_checkpoint: Checkpoint | None = Field(
        default=None, description="Newest checkpoint saved before the first anomaly."
    )


class LogPage(BaseModel):
    run_id: str
    lines: list[str]
    next_since: int
    eof: bool = Field(description="True when the job has finished and there are no more lines.")


class QueueEntry(BaseModel):
    run_id: str
    name: str
    status: RunStatus
    backend: str
    created_at: float


class QueueView(BaseModel):
    backend: str
    active: list[QueueEntry]


def to_dict(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json")


class ResourceClass(BaseModel):
    """A kind of machine a run can ask for, with its price and how fast it trains."""

    name: str
    hourly_usd: float = Field(ge=0)
    effective_flops: float = Field(gt=0, description="Sustained training FLOP/s, used to estimate run time.")
    backends: list[str] = Field(description="Backends that can provide this class.")
    cpu: str | None = None
    memory: str | None = None
    gpus: int = 0
    accelerator: str | None = Field(default=None, description="Cloud GPU type and count, e.g. 'L4:4' (Modal).")
    description: str = ""

    @property
    def paid(self) -> bool:
        return self.hourly_usd > 0


class CostEstimate(BaseModel):
    resource_class: str
    hourly_usd: float
    params: int = Field(description="Model parameters, approximately.")
    estimated_seconds: float
    estimated_usd: float
    max_seconds: float = Field(description="The run is stopped at this time cap.")
    max_usd: float = Field(description="Worst case: the price of running until the time cap.")
    budget_remaining_usd: float | None = None
    within_budget: bool = True
    needs_approval: bool = False


class Budget(BaseModel):
    subject: str
    limit_usd: float
    spent_usd: float = Field(description="Settled cost of finished runs.")
    held_usd: float = Field(description="Worst-case cost reserved for runs still going.")
    remaining_usd: float


class TaskInfo(BaseModel):
    id: str
    subject: str
    tool: str
    run_id: str
    created_at: float
    ttl_ms: int | None = None
