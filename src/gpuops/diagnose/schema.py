"""The diagnosis contract: what goes into the model and what must come out.

Failure classes are the fault injector's kinds plus `healthy`, so every
training label comes straight from ground truth. Each class has exactly one
correct next action, which keeps the action scoreable in evals.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

FailureClass = Literal["healthy", "lr_spike", "nan_loss", "data_stall", "oom", "bad_shard", "preemption"]
Action = Literal[
    "continue",
    "rollback_and_lower_lr",
    "rollback_and_add_safeguards",
    "fix_data_pipeline",
    "reduce_memory_and_resume",
    "rollback_and_skip_bad_data",
    "resume_from_checkpoint",
]

FAILURE_CLASSES: tuple[FailureClass, ...] = (
    "healthy",
    "lr_spike",
    "nan_loss",
    "data_stall",
    "oom",
    "bad_shard",
    "preemption",
)

# Fault injector kind -> failure class.
FAULT_TO_CLASS: dict[str, FailureClass] = {
    "lr_spike": "lr_spike",
    "nan": "nan_loss",
    "stall": "data_stall",
    "oom": "oom",
    "bad_shard": "bad_shard",
    "preemption": "preemption",
}

ACTION_FOR: dict[FailureClass, Action] = {
    "healthy": "continue",
    "lr_spike": "rollback_and_lower_lr",
    "nan_loss": "rollback_and_add_safeguards",
    "data_stall": "fix_data_pipeline",
    "oom": "reduce_memory_and_resume",
    "bad_shard": "rollback_and_skip_bad_data",
    "preemption": "resume_from_checkpoint",
}

CLASS_GLOSSARY: dict[FailureClass, str] = {
    "healthy": "nothing is wrong yet; training is progressing normally",
    "lr_spike": "the learning rate jumped well above its configured value",
    "nan_loss": "loss or gradients became NaN or Inf (numeric overflow)",
    "data_stall": "the data loader hung, so steps stopped or took far longer",
    "oom": "the process ran out of memory and died",
    "bad_shard": "a stretch of corrupt or garbage batches pushed the loss up",
    "preemption": "the job was terminated from outside (SIGTERM), not by its own error",
}


class MetricRow(BaseModel):
    """One row of the metric table: a bucket of steps, or a single recent step."""

    steps: str = Field(description="A step or a step range like '40-59'.")
    loss: str
    grad_norm: str
    lr: str
    step_ms: str


class DiagnosisInput(BaseModel):
    """Everything the diagnostician is allowed to look at. Rendered to text by `window.render`."""

    run_id: str
    status: Literal["running", "succeeded", "failed", "cancelled", "queued"]
    exit_code: int | None = None
    config: dict[str, Any]
    observed_steps: str = Field(description="First and last step in the window, e.g. '1-180'.")
    seconds_since_last_metric: float | None = None
    summary: list[MetricRow] = Field(description="The whole window in equal buckets: mean (max).")
    recent: list[MetricRow] = Field(description="The last few steps, one row each.")
    flags: list[str] = Field(description="Detector findings, one line each.")
    outliers: list[str] = Field(
        default_factory=list, description="Slow steps and loss jumps, grouped into runs of consecutive steps."
    )
    log_tail: list[str] = Field(description="The last log lines.")


class Diagnosis(BaseModel):
    """What the diagnostician returns. Kept flat so a 3B model can emit it reliably."""

    failure_class: FailureClass
    onset_step: int | None = Field(description="First step where the failure shows, or null if healthy.")
    evidence: list[str] = Field(description="1 to 4 short facts from the input, each citing a step or value.")
    root_cause: str = Field(description="One or two sentences.")
    action: Action
    recommended_action: str = Field(description="One or two sentences an operator can act on.")
    confidence: float = Field(description="0 to 1.")

    @field_validator("evidence")
    @classmethod
    def _evidence(cls, v: list[str]) -> list[str]:
        v = [s.strip() for s in v if s and s.strip()]
        if not v:
            raise ValueError("at least one piece of evidence is required")
        return v[:4]

    @field_validator("confidence")
    @classmethod
    def _confidence(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        return v


class DiagnosisResult(BaseModel):
    """`diagnose_run`'s output: the diagnosis plus where it came from."""

    run_id: str
    diagnosis: Diagnosis
    diagnosed_by: str = Field(description="'rules' or 'ollama:<model>'.")
    fallback_reason: str | None = Field(
        default=None, description="Set when the model could not answer and the rules answered instead."
    )
    latency_ms: float


def diagnosis_json_schema() -> dict[str, Any]:
    """Diagnosis as a plain JSON schema for constrained decoding (Ollama, structured outputs).

    No numeric or length constraints: several decoders ignore or reject them, so
    the pydantic model checks those after parsing.
    """
    return {
        "type": "object",
        "properties": {
            "failure_class": {"type": "string", "enum": list(FAILURE_CLASSES)},
            "onset_step": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "evidence": {"type": "array", "items": {"type": "string"}},
            "root_cause": {"type": "string"},
            "action": {"type": "string", "enum": list(dict.fromkeys(ACTION_FOR.values()))},
            "recommended_action": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": [
            "failure_class",
            "onset_step",
            "evidence",
            "root_cause",
            "action",
            "recommended_action",
            "confidence",
        ],
        "additionalProperties": False,
    }
