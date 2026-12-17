"""Runtime configuration, read from environment variables.

Everything the server needs lives here so the process itself stays stateless:
two replicas started with the same settings are interchangeable.
"""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    database_url: str = "sqlite:///.gpuops/gpuops.db"
    """`sqlite:///path` for local dev, `postgresql://...` for anything shared."""

    backend: str = "local"
    """Which compute backend runs jobs: `local` (subprocesses) or `kubernetes`."""

    artifact_root: str = ".gpuops/artifacts"
    """Where checkpoints and archived logs go. A path, `file://` URI or `s3://bucket/prefix`."""

    ingest_url: str = "http://127.0.0.1:8765"
    """Base URL that training jobs use to reach the ingest API."""

    ingest_host: str = "127.0.0.1"
    ingest_port: int = 8765

    ingest_secret: str = field(default_factory=lambda: secrets.token_hex(32))
    """Key for per-run ingest tokens. Set it explicitly when you run more than one replica."""

    python: str = ""
    """Interpreter the local backend uses to start jobs. Empty means the server's own."""

    local_job_dir: str = ".gpuops/jobs"
    """Where the local backend keeps each job's log and exit code."""

    k8s_namespace: str = "gpuops-jobs"
    k8s_image: str = "gpuops-job:dev"
    k8s_queue: str | None = None
    """Kueue LocalQueue name. When set, Jobs are created suspended and Kueue admits them."""

    k8s_job_secret: str | None = None
    """Secret whose keys become env vars in every job pod (for example S3 credentials)."""

    stall_seconds: float = 120.0
    """A running job that reports no metrics for this long is flagged as stalled."""

    @classmethod
    def from_env(cls) -> Settings:
        kwargs: dict[str, object] = {
            "database_url": _env("GPUOPS_DATABASE_URL", cls.database_url),
            "backend": _env("GPUOPS_BACKEND", cls.backend),
            "artifact_root": _env("GPUOPS_ARTIFACT_ROOT", cls.artifact_root),
            "ingest_url": _env("GPUOPS_INGEST_URL", cls.ingest_url),
            "ingest_host": _env("GPUOPS_INGEST_HOST", cls.ingest_host),
            "ingest_port": int(_env("GPUOPS_INGEST_PORT", str(cls.ingest_port))),
            "python": _env("GPUOPS_PYTHON", cls.python),
            "local_job_dir": _env("GPUOPS_LOCAL_JOB_DIR", cls.local_job_dir),
            "k8s_namespace": _env("GPUOPS_K8S_NAMESPACE", cls.k8s_namespace),
            "k8s_image": _env("GPUOPS_K8S_IMAGE", cls.k8s_image),
            "k8s_queue": os.environ.get("GPUOPS_K8S_QUEUE") or None,
            "k8s_job_secret": os.environ.get("GPUOPS_K8S_JOB_SECRET") or None,
            "stall_seconds": float(_env("GPUOPS_STALL_SECONDS", str(cls.stall_seconds))),
        }
        if secret := os.environ.get("GPUOPS_INGEST_SECRET"):
            kwargs["ingest_secret"] = secret
        return cls(**kwargs)  # type: ignore[arg-type]

    def artifact_uri(self, *parts: str) -> str:
        """Join `parts` under the artifact root and return a URI the job can write to."""
        root = self.artifact_root.rstrip("/")
        if "://" not in root:
            root = Path(root).resolve().as_uri()
        return "/".join([root, *parts])
