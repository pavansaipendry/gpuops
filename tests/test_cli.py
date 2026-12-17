"""The `gpuops serve` entry point, started as a real subprocess over stdio."""

import sys

import pytest
from mcp import Client, StdioServerParameters

from .conftest import free_port

pytestmark = pytest.mark.anyio


async def test_stdio_server_starts_and_lists_tools(tmp_path):
    port = free_port()
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "gpuops.cli", "serve"],
        env={
            "GPUOPS_DATABASE_URL": f"sqlite:///{tmp_path / 'db.sqlite'}",
            "GPUOPS_ARTIFACT_ROOT": str(tmp_path / "artifacts"),
            "GPUOPS_LOCAL_JOB_DIR": str(tmp_path / "jobs"),
            "GPUOPS_INGEST_PORT": str(port),
            "GPUOPS_INGEST_URL": f"http://127.0.0.1:{port}",
        },
    )
    async with Client(params) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        assert {"launch_run", "detect_anomalies", "rollback_run"} <= names
        listed = await client.call_tool("list_runs", {})
        assert listed.structured_content == {"runs": []}
