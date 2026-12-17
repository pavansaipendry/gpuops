from __future__ import annotations

from ..config import Settings
from .base import Backend, BackendError, JobSpec, JobState, JobStatus, LogChunk


def make_backend(settings: Settings) -> Backend:
    if settings.backend == "local":
        from .local import LocalBackend

        return LocalBackend(settings.local_job_dir, python=settings.python or None)
    if settings.backend == "kubernetes":
        from .kubernetes import KubernetesBackend

        return KubernetesBackend(
            settings.k8s_namespace, settings.k8s_image, queue=settings.k8s_queue, env_secret=settings.k8s_job_secret
        )
    raise ValueError(f"unknown backend {settings.backend!r}; expected 'local' or 'kubernetes'")


__all__ = ["Backend", "BackendError", "JobSpec", "JobState", "JobStatus", "LogChunk", "make_backend"]
