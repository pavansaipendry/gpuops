import math

import pytest

from gpuops.models import FaultSpec, RunStatus, TrainConfig
from gpuops.store import NotFound, RunStore


@pytest.fixture
def store(db):
    return RunStore(db)


def test_create_and_get_run(store):
    run = store.create_run(name="a", backend="fake", config=TrainConfig(max_steps=10), fault=None)
    got = store.get_run(run.id)
    assert got.status == RunStatus.QUEUED
    assert got.config.max_steps == 10
    assert got.fault is None
    assert got.last_step is None


def test_fault_round_trips(store):
    fault = FaultSpec(kind="lr_spike", at_step=5, factor=10)
    run = store.create_run(name="a", backend="fake", config=TrainConfig(), fault=fault)
    assert store.get_run(run.id).fault == fault


def test_unknown_run(store):
    with pytest.raises(NotFound):
        store.get_run("run-nope")


def test_terminal_status_is_sticky(store):
    run = store.create_run(name="a", backend="fake", config=TrainConfig())
    assert store.set_status(run.id, RunStatus.CANCELLED)
    assert not store.set_status(run.id, RunStatus.SUCCEEDED)
    assert store.get_run(run.id).status == RunStatus.CANCELLED
    assert store.get_run(run.id).finished_at is not None


def test_metrics_paging_and_upsert(store):
    run = store.create_run(name="a", backend="fake", config=TrainConfig())
    store.add_metrics(run.id, [(s, "loss", 3.0 - s / 100) for s in range(1, 26)])
    store.add_metrics(run.id, [(5, "loss", 9.9)])  # a retried batch overwrites, never duplicates
    page, cursor = store.metric_series(run.id, "loss", since=0, limit=10)
    assert [p.step for p in page] == list(range(1, 11))
    assert cursor == 10
    page, cursor = store.metric_series(run.id, "loss", since=20, limit=10)
    assert [p.step for p in page] == [21, 22, 23, 24, 25]
    assert cursor is None
    page, _ = store.metric_series(run.id, "loss", since=4, limit=1)
    assert page[0].value == 9.9
    assert store.get_run(run.id).last_step == 25


def test_non_finite_values_survive_storage(store):
    run = store.create_run(name="a", backend="fake", config=TrainConfig())
    store.add_metrics(run.id, [(1, "loss", math.nan), (2, "loss", math.inf), (3, "loss", -math.inf)])
    page, _ = store.metric_series(run.id, "loss")
    assert [p.value for p in page] == ["nan", "inf", "-inf"]
    assert store.get_run(run.id).last_loss == "-inf"


def test_checkpoints_and_lineage(store):
    parent = store.create_run(name="p", backend="fake", config=TrainConfig())
    ck = store.add_checkpoint(parent.id, step=50, loss=1.5, uri="file:///x", sha256="a" * 64, size_bytes=10)
    again = store.add_checkpoint(parent.id, step=50, loss=1.5, uri="file:///x", sha256="a" * 64, size_bytes=10)
    assert again.id == ck.id
    child = store.create_run(
        name="c", backend="fake", config=TrainConfig(), parent_run_id=parent.id, resume_checkpoint_id=ck.id
    )
    grandchild = store.create_run(name="g", backend="fake", config=TrainConfig(), parent_run_id=child.id)
    assert store.lineage(grandchild.id) == [parent.id, child.id, grandchild.id]
    assert [c.step for c in store.list_checkpoints(parent.id)] == [50]
    assert store.get_checkpoint(ck.id).loss == 1.5


def test_nan_checkpoint_loss_is_stored_as_unknown(store):
    run = store.create_run(name="a", backend="fake", config=TrainConfig())
    ck = store.add_checkpoint(run.id, step=1, loss=math.nan, uri="file:///x", sha256="b" * 64, size_bytes=1)
    assert ck.loss is None


def test_list_runs_filters_by_status(store):
    a = store.create_run(name="a", backend="fake", config=TrainConfig())
    b = store.create_run(name="b", backend="fake", config=TrainConfig())
    store.set_status(b.id, RunStatus.FAILED)
    assert [r.id for r in store.list_runs(status=[RunStatus.QUEUED])] == [a.id]
    assert {r.id for r in store.list_runs()} == {a.id, b.id}
