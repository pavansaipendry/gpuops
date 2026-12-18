import httpx
import pytest
from starlette.applications import Starlette

from gpuops.models import TrainConfig
from gpuops.tokens import ingest_token

from .conftest import SECRET

pytestmark = pytest.mark.anyio


@pytest.fixture
def client(app):
    asgi = Starlette(routes=app.ingest.routes())
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="http://ingest")


def auth(run_id: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {ingest_token(SECRET, run_id)}"}


async def test_metrics_need_the_runs_own_token(app, client):
    a = app.service.launch("a", TrainConfig())
    b = app.service.launch("b", TrainConfig())
    body = {"points": [{"step": 1, "metrics": {"loss": 2.0}}]}
    assert (await client.post(f"/v1/runs/{a.id}/metrics", json=body)).status_code == 401
    assert (await client.post(f"/v1/runs/{a.id}/metrics", json=body, headers=auth(b.id))).status_code == 401
    ok = await client.post(f"/v1/runs/{a.id}/metrics", json=body, headers=auth(a.id))
    assert ok.status_code == 200
    assert ok.json() == {"accepted": 1, "status": "running"}


async def test_nan_and_infinity_are_accepted(app, client):
    run = app.service.launch("a")
    raw = '{"points": [{"step": 7, "metrics": {"loss": NaN, "grad_norm": Infinity}}]}'
    resp = await client.post(f"/v1/runs/{run.id}/metrics", content=raw, headers=auth(run.id))
    assert resp.status_code == 200
    q = app.service.query_metrics(run.id)
    values = {s.key: s.points[0].value for s in q.series}
    assert values == {"grad_norm": "inf", "loss": "nan"}


async def test_bad_bodies_are_rejected(app, client):
    run = app.service.launch("a")
    resp = await client.post(f"/v1/runs/{run.id}/metrics", content="{nope", headers=auth(run.id))
    assert resp.status_code == 400
    resp = await client.post(f"/v1/runs/{run.id}/metrics", json={"points": [{"step": -1}]}, headers=auth(run.id))
    assert resp.status_code == 422


async def test_unknown_run_is_404(client):
    resp = await client.post("/v1/runs/run-missing/metrics", json={"points": []}, headers=auth("run-missing"))
    assert resp.status_code == 404


async def test_checkpoint_uri_must_be_under_the_runs_prefix(app, client):
    run = app.service.launch("a")
    prefix = app.service.checkpoint_prefix(run.id)
    good = {"step": 10, "loss": 2.0, "uri": f"{prefix}/ckpt-0000010.pt", "sha256": "f" * 64, "size_bytes": 5}
    resp = await client.post(f"/v1/runs/{run.id}/checkpoints", json=good, headers=auth(run.id))
    assert resp.status_code == 200
    for uri in ("file:///etc/passwd", f"{prefix}/../other/ckpt.pt", f"{prefix}-evil/ckpt.pt"):
        bad = {**good, "uri": uri, "step": 20}
        resp = await client.post(f"/v1/runs/{run.id}/checkpoints", json=bad, headers=auth(run.id))
        assert resp.status_code == 422, uri
    assert [c.step for c in app.service.store.list_checkpoints(run.id)] == [10]


async def test_ingest_publishes_resource_updates(app, client):
    run = app.service.launch("a")
    seen = []
    app.bus.subscribe(lambda event: seen.append(event.uri))
    body = {"points": [{"step": 1, "metrics": {"loss": 2.0, "lr": 0.1}}]}
    await client.post(f"/v1/runs/{run.id}/metrics", json=body, headers=auth(run.id))
    assert seen == [f"run://{run.id}/metrics/loss", f"run://{run.id}/metrics/lr"]


async def test_healthz(client):
    assert (await client.get("/healthz")).json() == {"ok": True}
