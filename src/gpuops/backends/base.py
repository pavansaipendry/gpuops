"""The compute backend interface.

Everything that touches a cluster or a cloud goes through this. A backend knows
how to start a process somewhere, tell you whether it is still alive, hand back
its log lines and stop it. It knows nothing about training, metrics or budgets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol


class JobState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class JobSpec:
    run_id: str
    argv: list[str]
    env: dict[str, str] = field(default_factory=dict)
    cpu: str = "1"
    memory: str = "1Gi"
    gpus: int = 0
    team: str | None = None
    """The caller's team, used to pick a per-team queue where the backend has queues."""
    max_seconds: float | None = None
    """The run's time cap. Backends that can enforce it themselves should, as a second guard."""
    accelerator: str | None = None
    """Cloud GPU type and count, such as `L4:4`, for backends that rent by type (Modal)."""


@dataclass(frozen=True)
class JobStatus:
    state: JobState
    exit_code: int | None = None
    message: str | None = None


@dataclass(frozen=True)
class LogChunk:
    lines: list[str]
    next_since: int
    finished: bool


class BackendError(RuntimeError):
    pass


class Backend(Protocol):
    name: str

    def submit(self, spec: JobSpec) -> str:
        """Start the job and return an opaque reference to it."""
        ...

    def status(self, ref: str) -> JobStatus: ...

    def logs(self, ref: str, since: int = 0, limit: int = 200) -> LogChunk:
        """Log lines after line number `since` (0-based count of lines already read)."""
        ...

    def cancel(self, ref: str) -> None: ...
