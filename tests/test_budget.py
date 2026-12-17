"""Money: estimates, approvals, budget holds, settlement, time caps and ownership."""

from __future__ import annotations

import os
import threading
import time

import pytest

from gpuops.auth import ADMIN, READ, SPEND, WRITE, AccessDenied, Principal
from gpuops.backends.base import BackendError
from gpuops.budget import CAP_FACTOR, CAP_SLACK_SECONDS, Ledger, estimate, load_price_book
from gpuops.db import Database
from gpuops.models import RunStatus, TrainConfig
from gpuops.server import App
from gpuops.service import ApprovalRequired, ServiceError
from gpuops.store import NotFound

ALICE = Principal("alice", frozenset({READ, WRITE, SPEND}), team="vision")
BOB = Principal("bob", frozenset({READ, WRITE, SPEND}), team="nlp")
NO_SPEND = Principal("carol", frozenset({READ, WRITE}))
ADMIN_USER = Principal("root", frozenset({ADMIN}))

SMALL = TrainConfig(max_steps=50)


@pytest.fixture
def service(app: App):
    return app.service


def paid_launch(service, caller=ALICE, config=SMALL, **kw):
    est = service.estimate(config, "gpu-test", caller)
    return service.launch("paid", config, caller=caller, resource_class="gpu-test", approved_usd=est.max_usd, **kw)


def test_free_class_needs_no_approval_and_holds_nothing(service):
    est = service.estimate(SMALL, "cpu", ALICE)
    assert est.max_usd == 0 and not est.needs_approval
    assert est.budget_remaining_usd is None
    run = service.launch("free", SMALL, caller=ALICE)
    assert run.max_usd == 0
    assert service.budget(ALICE).held_usd == 0


def test_estimate_scales_with_steps_and_caps_the_cost(service):
    small = service.estimate(TrainConfig(max_steps=100), "gpu-test", ALICE)
    big = service.estimate(TrainConfig(max_steps=10_000), "gpu-test", ALICE)
    assert big.estimated_seconds > small.estimated_seconds
    assert small.needs_approval and small.within_budget
    assert small.max_seconds == pytest.approx(small.estimated_seconds * CAP_FACTOR + CAP_SLACK_SECONDS, abs=0.2)
    assert small.max_usd == pytest.approx(small.max_seconds * 3.6 / 3600, abs=1e-3)
    assert small.budget_remaining_usd == 5.0


def test_resuming_estimates_only_the_remaining_steps():
    rc = load_price_book(None)["gpu-small"]
    whole = estimate(TrainConfig(max_steps=1000), rc)
    rest = estimate(TrainConfig(max_steps=1000), rc, resume_step=900)
    assert rest.estimated_seconds < whole.estimated_seconds


def test_unknown_or_unsupported_class_is_refused(service):
    with pytest.raises(ServiceError, match="unknown resource class"):
        service.estimate(SMALL, "tpu", ALICE)


def test_paid_launch_needs_spend_scope(service):
    est = service.estimate(SMALL, "gpu-test", NO_SPEND)
    with pytest.raises(AccessDenied, match="gpu:spend"):
        service.launch("x", SMALL, caller=NO_SPEND, resource_class="gpu-test", approved_usd=est.max_usd)


def test_paid_launch_needs_an_approval_that_covers_the_cap(service, fake_backend):
    est = service.estimate(SMALL, "gpu-test", ALICE)
    with pytest.raises(ApprovalRequired):
        service.launch("x", SMALL, caller=ALICE, resource_class="gpu-test")
    with pytest.raises(ApprovalRequired):
        service.launch("x", SMALL, caller=ALICE, resource_class="gpu-test", approved_usd=est.max_usd / 2)
    assert fake_backend.submitted == []
    assert service.list_runs(caller=ALICE) == []


def test_hold_then_settle_charges_wall_clock_time(service, fake_backend, db):
    run = paid_launch(service)
    assert run.approved_usd == run.max_usd > 0
    assert fake_backend.submitted[-1].gpus == 1
    budget = service.budget(ALICE)
    assert budget.held_usd == pytest.approx(run.max_usd)
    assert budget.remaining_usd == pytest.approx(5.0 - run.max_usd)

    # Pretend it ran for 100 seconds.
    db.execute("UPDATE runs SET started_at = ? WHERE id = ?", (time.time() - 100, run.id))
    fake_backend.finish(run.id)
    done = service.get(run.id, ALICE)
    assert done.status == RunStatus.SUCCEEDED
    budget = service.budget(ALICE)
    assert budget.held_usd == 0
    assert budget.spent_usd == pytest.approx(0.1, abs=0.01)

    # Settling again, from any replica, changes nothing.
    assert service.ledger.settle(done, 3.6) is False
    service.sweep()
    assert service.budget(ALICE).spent_usd == budget.spent_usd


def test_over_budget_launch_is_refused_and_leaves_no_run(service, fake_backend):
    service.set_budget(ADMIN_USER, "alice", 0.01)
    with pytest.raises(ServiceError, match="budget is left"):
        paid_launch(service)
    assert fake_backend.submitted == []
    assert service.list_runs(caller=ALICE) == []
    assert service.budget(ALICE).held_usd == 0


def test_holds_add_up_across_runs(service):
    first = paid_launch(service)
    service.set_budget(ADMIN_USER, "alice", first.max_usd * 1.5)
    with pytest.raises(ServiceError, match="budget"):
        paid_launch(service)


def test_time_cap_stops_a_hung_run_and_charges_at_most_the_cap(service, fake_backend, db):
    run = paid_launch(service)
    db.execute("UPDATE runs SET started_at = ? WHERE id = ?", (time.time() - run.max_seconds - 10, run.id))
    assert service.sweep() >= 1
    stopped = service.get(run.id, ALICE)
    assert stopped.status == RunStatus.CANCELLED
    assert "time cap" in (stopped.message or "")
    assert f"fake-{run.id}" in fake_backend.cancelled
    budget = service.budget(ALICE)
    assert budget.held_usd == 0
    assert budget.spent_usd == pytest.approx(run.max_usd)


def test_cancel_settles_right_away(service, db):
    run = paid_launch(service)
    service.cancel(run.id, ALICE)
    assert service.budget(ALICE).held_usd == 0


def test_failed_submit_releases_the_hold(service, fake_backend, monkeypatch):
    def boom(spec):
        raise BackendError("no capacity")

    monkeypatch.setattr(fake_backend, "submit", boom)
    with pytest.raises(ServiceError, match="no capacity"):
        paid_launch(service)
    assert service.budget(ALICE).held_usd == 0
    assert service.budget(ALICE).spent_usd == 0


def test_sweep_settles_runs_that_ended_while_nobody_looked(service, app):
    run = paid_launch(service)
    app.store.set_status(run.id, RunStatus.FAILED, message="node lost")
    assert run.id in service.ledger.unsettled()
    service.sweep()
    assert service.ledger.unsettled() == []
    assert service.budget(ALICE).held_usd == 0


def test_two_replicas_cannot_spend_the_same_dollars(app, settings, tmp_path):
    """Two processes share one database. The budget fits one run; exactly one launch wins."""
    url = settings.database_url if app.db.dialect == "sqlite" else os.environ["GPUOPS_TEST_POSTGRES_URL"]
    other = App(settings, backend=type(app.backend)(), db=Database(url))
    one = app.service.estimate(SMALL, "gpu-test", ALICE).max_usd
    app.service.set_budget(ADMIN_USER, "alice", one * 1.5)

    results: list[object] = []
    barrier = threading.Barrier(2)

    def go(svc):
        barrier.wait()
        try:
            results.append(paid_launch(svc))
        except ServiceError as exc:
            results.append(exc)

    threads = [threading.Thread(target=go, args=(s,)) for s in (app.service, other.service)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    other.db.close()
    assert sum(isinstance(r, ServiceError) for r in results) == 1
    assert app.service.budget(ALICE).held_usd == pytest.approx(one)


def test_runs_are_private_to_their_owner(service, fake_backend):
    run = service.launch("mine", SMALL, caller=ALICE)
    assert run.owner == "alice" and run.team == "vision"
    assert fake_backend.submitted[-1].team == "vision"
    with pytest.raises(NotFound):
        service.get(run.id, BOB)
    with pytest.raises(NotFound):
        service.cancel(run.id, BOB)
    with pytest.raises(NotFound):
        service.query_metrics(run.id, caller=BOB)
    assert service.list_runs(caller=BOB) == []
    assert [r.id for r in service.list_runs(caller=ADMIN_USER)] == [run.id]
    assert service.get(run.id, ADMIN_USER).id == run.id


def test_only_admins_set_or_read_other_budgets(service):
    with pytest.raises(AccessDenied):
        service.set_budget(ALICE, "alice", 1000)
    with pytest.raises(AccessDenied):
        service.budget(ALICE, "bob")
    assert service.set_budget(ADMIN_USER, "bob", 12).limit_usd == 12
    assert service.budget(ADMIN_USER, "bob").remaining_usd == 12
    with pytest.raises(ServiceError):
        service.set_budget(ADMIN_USER, "bob", -1)


def test_ledger_default_limit_applies_to_new_callers(db):
    ledger = Ledger(db, default_limit_usd=2.5)
    assert ledger.budget("new").limit_usd == 2.5
