import sys
import time
from types import SimpleNamespace

import pytest

from gpuops.backends.base import JobSpec, JobState
from gpuops.backends.kubernetes import QUEUE_LABEL, RUN_LABEL, TEAM_LABEL, KubernetesBackend, job_name
from gpuops.backends.local import LocalBackend


def wait_done(backend, ref, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = backend.status(ref)
        if st.state in (JobState.SUCCEEDED, JobState.FAILED):
            return st
        time.sleep(0.05)
    raise AssertionError("job did not finish")


# -- local -------------------------------------------------------------------------


@pytest.fixture
def local(tmp_path):
    return LocalBackend(tmp_path / "jobs", python=sys.executable)


def test_local_success_and_logs(local):
    script = "import sys\nfor i in range(5): print('hello', i)\nprint('oops', file=sys.stderr)"
    ref = local.submit(JobSpec(run_id="r1", argv=["{python}", "-c", script]))
    st = wait_done(local, ref)
    assert st.state == JobState.SUCCEEDED and st.exit_code == 0
    first = local.logs(ref, since=0, limit=3)
    assert first.lines == ["hello 0", "hello 1", "hello 2"]
    rest = local.logs(ref, since=first.next_since, limit=10)
    assert rest.lines == ["hello 3", "hello 4", "oops"]
    assert rest.finished


def test_local_failure_keeps_exit_code(local):
    ref = local.submit(JobSpec(run_id="r2", argv=["{python}", "-c", "raise SystemExit(3)"]))
    st = wait_done(local, ref)
    assert st.state == JobState.FAILED and st.exit_code == 3


def test_local_env_reaches_the_job(local):
    ref = local.submit(
        JobSpec(run_id="r3", argv=["{python}", "-c", "import os; print(os.environ['X'])"], env={"X": "42"})
    )
    wait_done(local, ref)
    assert local.logs(ref).lines == ["42"]


def test_local_cancel_sends_sigterm(local):
    script = (
        "import signal, sys, time\n"
        "signal.signal(signal.SIGTERM, lambda *a: (print('got sigterm', flush=True), sys.exit(143)))\n"
        "print('ready', flush=True)\n"
        "time.sleep(30)\n"
    )
    ref = local.submit(JobSpec(run_id="r4", argv=["{python}", "-c", script]))
    deadline = time.time() + 10
    while "ready" not in local.logs(ref).lines and time.time() < deadline:
        time.sleep(0.05)
    assert local.status(ref).state == JobState.RUNNING
    local.cancel(ref)
    st = wait_done(local, ref)
    assert st.exit_code == 143
    assert "got sigterm" in local.logs(ref).lines


def test_local_status_survives_a_new_backend_instance(local, tmp_path):
    ref = local.submit(JobSpec(run_id="r5", argv=["{python}", "-c", "print(1)"]))
    wait_done(local, ref)
    fresh = LocalBackend(tmp_path / "jobs")
    assert fresh.status(ref).state == JobState.SUCCEEDED


# -- kubernetes (against fake API objects) --------------------------------------------


class FakeBatch:
    def __init__(self):
        self.created = []
        self.deleted = []
        self.job = None

    def create_namespaced_job(self, namespace, body):
        self.created.append((namespace, body))

    def read_namespaced_job_status(self, name, namespace):
        return self.job

    def delete_namespaced_job(self, name, namespace, propagation_policy):
        self.deleted.append((name, propagation_policy))


class FakeCore:
    def __init__(self, pods=()):
        self.pods = list(pods)

    def list_namespaced_pod(self, namespace, label_selector):
        return SimpleNamespace(items=self.pods)

    def read_namespaced_pod_log(self, name, namespace):
        return "a\nb\nc\n"


def k8s_job(*, conditions=(), active=None, suspend=False):
    conds = [SimpleNamespace(type=t, status="True", message=m) for t, m in conditions]
    return SimpleNamespace(
        spec=SimpleNamespace(suspend=suspend), status=SimpleNamespace(conditions=conds, active=active)
    )


def pod(exit_code=None):
    terminated = SimpleNamespace(exit_code=exit_code) if exit_code is not None else None
    return SimpleNamespace(
        metadata=SimpleNamespace(name="p1", creation_timestamp=1),
        status=SimpleNamespace(container_statuses=[SimpleNamespace(state=SimpleNamespace(terminated=terminated))]),
    )


def test_job_name_is_dns_safe():
    name = job_name("run-ABC_123")
    assert name == "gpuops-run-abc-123"
    assert len(job_name("x" * 100)) <= 63


def test_manifest_is_locked_down_and_queued():
    kb = KubernetesBackend(
        "jobs", "img:1", queue="team-a", env_secret="s3-creds", batch_api=FakeBatch(), core_api=FakeCore()
    )
    m = kb.manifest(JobSpec(run_id="run-1", argv=["{python}", "-m", "x"], env={"T": "1"}, cpu="2", memory="2Gi"))
    assert m["spec"]["suspend"] is True
    assert m["metadata"]["labels"][QUEUE_LABEL] == "team-a"
    assert m["metadata"]["labels"][RUN_LABEL] == "run-1"
    pod_spec = m["spec"]["template"]["spec"]
    assert pod_spec["automountServiceAccountToken"] is False
    assert pod_spec["restartPolicy"] == "Never"
    container = pod_spec["containers"][0]
    assert container["command"] == ["python", "-m", "x"]
    assert container["env"] == [{"name": "T", "value": "1"}]
    assert container["resources"]["limits"] == {"cpu": "2", "memory": "2Gi"}
    assert container["envFrom"] == [{"secretRef": {"name": "s3-creds"}}]
    assert container["securityContext"]["allowPrivilegeEscalation"] is False


def test_manifest_uses_the_team_queue_gpus_and_time_cap():
    kb = KubernetesBackend("jobs", "img:1", queue="gpuops-{team}", batch_api=FakeBatch(), core_api=FakeCore())
    m = kb.manifest(JobSpec(run_id="run-1", argv=["true"], gpus=1, team="Vision Team", max_seconds=600.5))
    labels = m["metadata"]["labels"]
    assert labels[QUEUE_LABEL] == "gpuops-vision-team"
    assert labels[TEAM_LABEL] == "vision-team"
    assert m["spec"]["suspend"] is True
    assert m["spec"]["activeDeadlineSeconds"] == 601
    limits = m["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]
    assert limits["nvidia.com/gpu"] == "1"
    no_team = kb.manifest(JobSpec(run_id="run-2", argv=["true"]))
    assert no_team["metadata"]["labels"][QUEUE_LABEL] == "gpuops-default"
    assert "activeDeadlineSeconds" not in no_team["spec"]


def test_manifest_without_queue_is_not_suspended():
    kb = KubernetesBackend("jobs", "img:1", batch_api=FakeBatch(), core_api=FakeCore())
    m = kb.manifest(JobSpec(run_id="run-1", argv=["true"]))
    assert m["spec"]["suspend"] is False
    assert QUEUE_LABEL not in m["metadata"]["labels"]


def test_kubernetes_status_mapping():
    batch = FakeBatch()
    kb = KubernetesBackend("jobs", "img", batch_api=batch, core_api=FakeCore([pod(exit_code=137)]))
    batch.job = k8s_job(suspend=True)
    assert kb.status("j").state == JobState.PENDING
    batch.job = k8s_job(active=1)
    assert kb.status("j").state == JobState.RUNNING
    batch.job = k8s_job(conditions=[("Complete", None)])
    assert kb.status("j").state == JobState.SUCCEEDED
    batch.job = k8s_job(conditions=[("Failed", "BackoffLimitExceeded")])
    st = kb.status("j")
    assert st.state == JobState.FAILED and st.exit_code == 137 and st.message == "BackoffLimitExceeded"


def test_kubernetes_submit_logs_cancel():
    batch = FakeBatch()
    kb = KubernetesBackend("jobs", "img", batch_api=batch, core_api=FakeCore([pod()]))
    ref = kb.submit(JobSpec(run_id="run-9", argv=["true"]))
    assert ref == "gpuops-run-9"
    assert batch.created[0][0] == "jobs"
    batch.job = k8s_job(active=1)
    chunk = kb.logs(ref, since=1, limit=1)
    assert chunk.lines == ["b"] and chunk.next_since == 2 and not chunk.finished
    kb.cancel(ref)
    assert batch.deleted == [("gpuops-run-9", "Foreground")]
