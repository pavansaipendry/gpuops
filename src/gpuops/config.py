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
    """Which compute backend runs jobs: `local` (subprocesses), `kubernetes` or `modal` (cloud GPUs)."""

    artifact_root: str = ".gpuops/artifacts"
    """Where checkpoints and archived logs go. A path, `file://` URI or `s3://bucket/prefix`."""

    ingest_url: str = "http://127.0.0.1:8765"
    """Base URL that training jobs use to reach the ingest API."""

    ingest_host: str = "127.0.0.1"
    ingest_port: int = 8765

    public_ingest_url: str = ""
    """Base URL handed to training jobs that gpuops does not launch (`register_run`). They often run on
    another machine, so this is usually a public address. Empty means `ingest_url`."""

    ingest_secret: str = field(default_factory=lambda: secrets.token_hex(32))
    """Key for per-run ingest tokens. Set it explicitly when you run more than one replica."""

    python: str = ""
    """Interpreter the local backend uses to start jobs. Empty means the server's own."""

    local_job_dir: str = ".gpuops/jobs"
    """Where the local backend keeps each job's log and exit code."""

    k8s_namespace: str = "gpuops-jobs"
    k8s_image: str = "gpuops-job:dev"
    k8s_queue: str | None = None
    """Kueue LocalQueue name. When set, Jobs are created suspended and Kueue admits them.
    `{team}` is replaced with the caller's team, so `team-{team}` gives each team its own quota."""

    k8s_job_secret: str | None = None
    """Secret whose keys become env vars in every job pod (for example S3 credentials)."""

    stall_seconds: float = 120.0
    """A running job that reports no metrics for this long is flagged as stalled."""

    # -- Phase 2: auth, budgets, approvals ------------------------------------------------

    public_url: str = "http://127.0.0.1:8000/mcp"
    """This server's MCP endpoint as clients see it. Used as the OAuth resource identifier."""

    auth_issuer: str | None = None
    """OAuth issuer (for Keycloak, the realm URL). Setting it turns on bearer-token auth over HTTP."""

    auth_jwks_url: str | None = None
    """Where to fetch the issuer's signing keys. Default: `{auth_issuer}/protocol/openid-connect/certs`."""

    auth_audience: str = "gpuops"
    """The `aud` a token must carry to be accepted here."""

    state_keys: tuple[str, ...] = ()
    """Keys that seal multi-round-trip `requestState`. Every replica needs the same ones; empty
    means a key held by this process only, which is fine for stdio and a single HTTP worker."""

    price_book: str | None = None
    """Path to a JSON price book. Default: a free `cpu` class plus an example GPU class."""

    default_budget_usd: float = 5.0
    """Spending limit for a caller that has no budget set yet."""

    approval_usd: float = 0.0
    """Launches whose worst-case cost is above this ask the user first. 0 means every paid launch asks."""

    sweep_seconds: float = 15.0
    """How often a serving process reconciles active runs, enforcing time caps and settling costs."""

    # -- Phase 3: diagnosis ---------------------------------------------------------------

    diagnoser: str = "rules"
    """Who answers `diagnose_run`: `rules` (deterministic) or `ollama` (the fine-tuned model,
    falling back to the rules whenever it cannot give a valid, grounded answer)."""

    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "gpuops-diagnose"
    ollama_timeout: float = 60.0

    # -- Phase 4: Modal ----------------------------------------------------------------------

    modal_app: str = "gpuops-train"
    """Deployed Modal app that holds `run_job` (`modal deploy training/modal_app.py`)."""

    modal_ingest: str = "queue"
    """How Modal jobs report metrics: `queue` (through a Modal Queue that gpuops relays to its own
    ingest API, so gpuops can stay on localhost) or `direct` (to GPUOPS_INGEST_URL, which must then
    be reachable from the internet)."""

    @classmethod
    def from_env(cls) -> Settings:
        kwargs: dict[str, object] = {
            "database_url": _env("GPUOPS_DATABASE_URL", cls.database_url),
            "backend": _env("GPUOPS_BACKEND", cls.backend),
            "artifact_root": _env("GPUOPS_ARTIFACT_ROOT", cls.artifact_root),
            "ingest_url": _env("GPUOPS_INGEST_URL", cls.ingest_url),
            "ingest_host": _env("GPUOPS_INGEST_HOST", cls.ingest_host),
            "ingest_port": int(_env("GPUOPS_INGEST_PORT", str(cls.ingest_port))),
            "public_ingest_url": _env("GPUOPS_PUBLIC_INGEST_URL", cls.public_ingest_url),
            "python": _env("GPUOPS_PYTHON", cls.python),
            "local_job_dir": _env("GPUOPS_LOCAL_JOB_DIR", cls.local_job_dir),
            "k8s_namespace": _env("GPUOPS_K8S_NAMESPACE", cls.k8s_namespace),
            "k8s_image": _env("GPUOPS_K8S_IMAGE", cls.k8s_image),
            "k8s_queue": os.environ.get("GPUOPS_K8S_QUEUE") or None,
            "k8s_job_secret": os.environ.get("GPUOPS_K8S_JOB_SECRET") or None,
            "stall_seconds": float(_env("GPUOPS_STALL_SECONDS", str(cls.stall_seconds))),
        }
        kwargs.update(
            public_url=_env("GPUOPS_PUBLIC_URL", cls.public_url),
            auth_issuer=os.environ.get("GPUOPS_AUTH_ISSUER") or None,
            auth_jwks_url=os.environ.get("GPUOPS_AUTH_JWKS_URL") or None,
            auth_audience=_env("GPUOPS_AUTH_AUDIENCE", cls.auth_audience),
            state_keys=tuple(k for k in _env("GPUOPS_STATE_KEYS", "").split(",") if k),
            price_book=os.environ.get("GPUOPS_PRICE_BOOK") or None,
            default_budget_usd=float(_env("GPUOPS_DEFAULT_BUDGET_USD", str(cls.default_budget_usd))),
            approval_usd=float(_env("GPUOPS_APPROVAL_USD", str(cls.approval_usd))),
            sweep_seconds=float(_env("GPUOPS_SWEEP_SECONDS", str(cls.sweep_seconds))),
            diagnoser=_env("GPUOPS_DIAGNOSER", cls.diagnoser),
            ollama_url=_env("GPUOPS_OLLAMA_URL", cls.ollama_url),
            ollama_model=_env("GPUOPS_OLLAMA_MODEL", cls.ollama_model),
            ollama_timeout=float(_env("GPUOPS_OLLAMA_TIMEOUT", str(cls.ollama_timeout))),
            modal_app=_env("GPUOPS_MODAL_APP", cls.modal_app),
            modal_ingest=_env("GPUOPS_MODAL_INGEST", cls.modal_ingest),
        )
        if secret := os.environ.get("GPUOPS_INGEST_SECRET"):
            kwargs["ingest_secret"] = secret
        return cls(**kwargs)  # type: ignore[arg-type]

    @property
    def external_ingest_url(self) -> str:
        return (self.public_ingest_url or self.ingest_url).rstrip("/")

    def artifact_uri(self, *parts: str) -> str:
        """Join `parts` under the artifact root and return a URI the job can write to."""
        root = self.artifact_root.rstrip("/")
        if "://" not in root:
            root = Path(root).resolve().as_uri()
        return "/".join([root, *parts])
