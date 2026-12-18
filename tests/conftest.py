from __future__ import annotations

import json
import os
import socket
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from gpuops.backends.base import JobSpec, JobState, JobStatus, LogChunk
from gpuops.config import Settings
from gpuops.db import Database
from gpuops.server import App

SECRET = "test-secret"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass
class FakeBackend:
    """A backend whose jobs do nothing; tests set their state by hand."""

    name: str = "fake"
    submitted: list[JobSpec] = field(default_factory=list)
    states: dict[str, JobStatus] = field(default_factory=dict)
    cancelled: list[str] = field(default_factory=list)
    log_lines: dict[str, list[str]] = field(default_factory=dict)

    def submit(self, spec: JobSpec) -> str:
        self.submitted.append(spec)
        ref = f"fake-{spec.run_id}"
        self.states[ref] = JobStatus(JobState.RUNNING)
        return ref

    def status(self, ref: str) -> JobStatus:
        return self.states[ref]

    def logs(self, ref: str, since: int = 0, limit: int = 200) -> LogChunk:
        lines = self.log_lines.get(ref, [])[since : since + limit]
        done = self.states[ref].state in (JobState.SUCCEEDED, JobState.FAILED)
        return LogChunk(lines=lines, next_since=since + len(lines), finished=done)

    def cancel(self, ref: str) -> None:
        self.cancelled.append(ref)

    def finish(self, run_id: str, code: int = 0) -> None:
        state = JobState.SUCCEEDED if code == 0 else JobState.FAILED
        self.states[f"fake-{run_id}"] = JobStatus(state, exit_code=code)


def _db_urls() -> list[str]:
    urls = ["sqlite"]
    if os.environ.get("GPUOPS_TEST_POSTGRES_URL"):
        urls.append("postgres")
    return urls


@pytest.fixture(params=_db_urls())
def db(request: pytest.FixtureRequest, tmp_path: Path):
    if request.param == "sqlite":
        database = Database(f"sqlite:///{tmp_path / 'gpuops.db'}")
    else:
        database = Database(os.environ["GPUOPS_TEST_POSTGRES_URL"])
        for table in ("run_logs", "checkpoints", "metrics", "ledger", "budgets", "tasks", "used_approvals", "runs"):
            database.execute(f"DROP TABLE IF EXISTS {table}")
    database.migrate()
    yield database
    database.close()


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


PRICE_BOOK = [
    {
        "name": "cpu",
        "hourly_usd": 0.0,
        "effective_flops": 4e10,
        "backends": ["fake", "local", "kubernetes"],
        "description": "free",
    },
    {
        "name": "gpu-test",
        "hourly_usd": 3.6,
        "effective_flops": 4e10,
        "backends": ["fake"],
        "gpus": 1,
        "description": "a paid class for tests: a tenth of a cent a second",
    },
]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    port = free_port()
    book = tmp_path / "prices.json"
    book.write_text(json.dumps(PRICE_BOOK))
    return Settings(
        price_book=str(book),
        database_url=f"sqlite:///{tmp_path / 'gpuops.db'}",
        artifact_root=str(tmp_path / "artifacts"),
        local_job_dir=str(tmp_path / "jobs"),
        ingest_url=f"http://127.0.0.1:{port}",
        ingest_port=port,
        ingest_secret=SECRET,
        stall_seconds=120.0,
    )


@pytest.fixture
def fake_backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def app(settings: Settings, db: Database, fake_backend: FakeBackend) -> App:
    return App(settings, backend=fake_backend, db=db)


@pytest.fixture
def ingest_server(app: App, settings: Settings):
    """The app's ingest API served over real HTTP on a background thread, for clients that are not
    async (the reporter, and jobs in a subprocess). Yields its base URL."""
    import threading
    import time

    import uvicorn
    from starlette.applications import Starlette

    server = uvicorn.Server(
        uvicorn.Config(
            Starlette(routes=app.ingest.routes()),
            host="127.0.0.1",
            port=settings.ingest_port,
            log_level="warning",
            lifespan="off",
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("the ingest server did not start")
        time.sleep(0.02)
    yield settings.ingest_url
    server.should_exit = True
    thread.join(10)
