"""Run jobs as Kubernetes Jobs, optionally admitted through Kueue.

gpuops talks to the cluster with its own ServiceAccount, limited by RBAC to one
namespace. The caller's credentials never reach the cluster.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .base import BackendError, JobSpec, JobState, JobStatus, LogChunk

RUN_LABEL = "gpuops.dev/run-id"
QUEUE_LABEL = "kueue.x-k8s.io/queue-name"


TEAM_LABEL = "gpuops.dev/team"
GPU_RESOURCE = "nvidia.com/gpu"


def queue_for(template: str | None, team: str | None) -> str | None:
    """Fill `{team}` in the queue template. A run with no team goes to the `default` team's queue."""
    if not template:
        return None
    # Queue names are DNS names: no underscores or dots.
    return template.replace("{team}", _label_value(team or "default").replace("_", "-").replace(".", "-"))


def _label_value(value: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "-_." else "-" for c in value.lower())
    return cleaned.strip("-_.")[:63] or "default"


def job_name(run_id: str) -> str:
    name = re.sub(r"[^a-z0-9-]", "-", f"gpuops-{run_id}".lower())
    return name[:63].rstrip("-")


class KubernetesBackend:
    name = "kubernetes"

    def __init__(
        self,
        namespace: str,
        image: str,
        *,
        queue: str | None = None,
        env_secret: str | None = None,
        batch_api: Any = None,
        core_api: Any = None,
        ttl_seconds_after_finished: int = 3600,
    ) -> None:
        self.namespace = namespace
        self.image = image
        self.queue = queue
        self.env_secret = env_secret
        self.ttl = ttl_seconds_after_finished
        if batch_api is None or core_api is None:
            from kubernetes import client, config

            try:
                config.load_incluster_config()
            except config.ConfigException:
                config.load_kube_config()
            batch_api = batch_api or client.BatchV1Api()
            core_api = core_api or client.CoreV1Api()
        self.batch = batch_api
        self.core = core_api

    def manifest(self, spec: JobSpec) -> dict[str, Any]:
        """The Job object for `spec`, as a plain dict (easy to test, easy to log)."""
        argv = ["python" if a == "{python}" else a for a in spec.argv]
        labels = {RUN_LABEL: spec.run_id, "app.kubernetes.io/managed-by": "gpuops"}
        if spec.team:
            labels[TEAM_LABEL] = _label_value(spec.team)
        queue = queue_for(self.queue, spec.team)
        if queue:
            labels[QUEUE_LABEL] = queue
        resources: dict[str, Any] = {"cpu": spec.cpu, "memory": spec.memory}
        if spec.gpus:
            resources[GPU_RESOURCE] = str(spec.gpus)
        container: dict[str, Any] = {
            "name": "train",
            "image": self.image,
            "imagePullPolicy": "IfNotPresent",
            "command": argv,
            "env": [{"name": k, "value": v} for k, v in sorted(spec.env.items())],
            "resources": {"requests": resources, "limits": resources},
            "securityContext": {"allowPrivilegeEscalation": False, "runAsNonRoot": True},
        }
        if self.env_secret:
            container["envFrom"] = [{"secretRef": {"name": self.env_secret}}]
        return {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {"name": job_name(spec.run_id), "namespace": self.namespace, "labels": labels},
            "spec": {
                # Kueue un-suspends the Job when the queue admits it.
                "suspend": bool(queue),
                "backoffLimit": 0,
                # A second time cap that holds even if every gpuops replica is down. Kubernetes
                # pauses this clock while Kueue keeps the Job suspended.
                **({"activeDeadlineSeconds": math.ceil(spec.max_seconds)} if spec.max_seconds else {}),
                "ttlSecondsAfterFinished": self.ttl,
                "template": {
                    "metadata": {"labels": {RUN_LABEL: spec.run_id}},
                    "spec": {
                        "restartPolicy": "Never",
                        "automountServiceAccountToken": False,
                        "containers": [container],
                    },
                },
            },
        }

    def submit(self, spec: JobSpec) -> str:
        body = self.manifest(spec)
        try:
            self.batch.create_namespaced_job(namespace=self.namespace, body=body)
        except Exception as exc:  # the client raises ApiException; keep the import optional
            raise BackendError(f"could not create Job: {exc}") from exc
        return body["metadata"]["name"]

    def status(self, ref: str) -> JobStatus:
        try:
            job = self.batch.read_namespaced_job_status(name=ref, namespace=self.namespace)
        except Exception as exc:
            if getattr(exc, "status", None) == 404:
                return JobStatus(JobState.FAILED, message="Job no longer exists in the cluster")
            raise BackendError(f"could not read Job {ref}: {exc}") from exc
        st = job.status
        for cond in st.conditions or []:
            if cond.status != "True":
                continue
            if cond.type == "Complete":
                return JobStatus(JobState.SUCCEEDED, exit_code=0)
            if cond.type == "Failed":
                return JobStatus(JobState.FAILED, exit_code=self._exit_code(ref), message=cond.message)
        if job.spec.suspend:
            return JobStatus(JobState.PENDING, message="waiting for Kueue admission")
        if st.active:
            return JobStatus(JobState.RUNNING)
        return JobStatus(JobState.PENDING)

    def _pod(self, ref: str) -> Any | None:
        pods = self.core.list_namespaced_pod(namespace=self.namespace, label_selector=f"job-name={ref}")
        items = sorted(pods.items or [], key=lambda p: p.metadata.creation_timestamp or 0)
        return items[-1] if items else None

    def _exit_code(self, ref: str) -> int | None:
        pod = self._pod(ref)
        if pod is None or not pod.status or not pod.status.container_statuses:
            return None
        term = pod.status.container_statuses[0].state.terminated
        return term.exit_code if term else None

    def logs(self, ref: str, since: int = 0, limit: int = 200) -> LogChunk:
        pod = self._pod(ref)
        lines: list[str] = []
        if pod is not None:
            try:
                text = self.core.read_namespaced_pod_log(name=pod.metadata.name, namespace=self.namespace)
                lines = text.splitlines()
            except Exception:
                lines = []
        page = lines[since : since + limit]
        finished = self.status(ref).state in (JobState.SUCCEEDED, JobState.FAILED)
        return LogChunk(lines=page, next_since=since + len(page), finished=finished)

    def cancel(self, ref: str) -> None:
        try:
            self.batch.delete_namespaced_job(name=ref, namespace=self.namespace, propagation_policy="Foreground")
        except Exception as exc:
            if getattr(exc, "status", None) != 404:
                raise BackendError(f"could not delete Job {ref}: {exc}") from exc
