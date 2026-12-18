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
    if settings.backend == "modal":
        from .modal_backend import VOLUME_MOUNT, ModalBackend

        root = settings.artifact_root
        if not (root.startswith("s3://") or root.rstrip("/").startswith(VOLUME_MOUNT + "/")):
            raise ValueError(
                f"with the modal backend, checkpoints must go where the job containers can write and read "
                f"them: set GPUOPS_ARTIFACT_ROOT to a path under {VOLUME_MOUNT}/ (the gpuops-train volume, "
                f"for example /vol/gpuops) or to an s3:// prefix, not {root!r}"
            )
        return ModalBackend(settings.ingest_url, ingest=settings.modal_ingest, app_name=settings.modal_app)
    raise ValueError(f"unknown backend {settings.backend!r}; expected 'local', 'kubernetes' or 'modal'")


__all__ = ["Backend", "BackendError", "JobSpec", "JobState", "JobStatus", "LogChunk", "make_backend"]
