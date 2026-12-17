"""Against a real Keycloak with deploy/keycloak/realm-gpuops.json imported.

docker compose --profile auth up -d keycloak
GPUOPS_TEST_KEYCLOAK_URL=http://127.0.0.1:8081 pytest tests/test_keycloak.py
"""

from __future__ import annotations

import os
from dataclasses import replace

import httpx2
import pytest
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from gpuops.server import App

from .conftest import free_port
from .test_auth import bearer, running

BASE = os.environ.get("GPUOPS_TEST_KEYCLOAK_URL")
pytestmark = [pytest.mark.anyio, pytest.mark.skipif(not BASE, reason="set GPUOPS_TEST_KEYCLOAK_URL")]


async def token(user: str, scope: str) -> str:
    issuer = f"{BASE}/realms/gpuops"
    async with httpx2.AsyncClient() as http:
        r = await http.post(
            f"{issuer}/protocol/openid-connect/token",
            data={
                "grant_type": "password",
                "client_id": "gpuops-dev",
                "username": user,
                "password": f"{user}-dev-only",
                "scope": scope,
            },
        )
        r.raise_for_status()
        return r.json()["access_token"]


async def test_keycloak_tokens_drive_scopes_and_ownership(settings, fake_backend):
    port = free_port()
    keyed = replace(settings, auth_issuer=f"{BASE}/realms/gpuops", public_url=f"http://127.0.0.1:{port}/mcp")
    app = App(keyed, backend=fake_backend)
    assert app.auth_enabled
    async with running(app, port) as url:
        # bob asks for gpu:spend but does not hold the role, so Keycloak leaves it out.
        bob = await token("bob", "runs:read runs:write gpu:spend")
        async with Client(streamable_http_client(url + "/mcp", http_client=bearer(bob))) as c:
            paid = await c.call_tool("launch_run", {"name": "b", "resource_class": "gpu-test"})
            assert paid.is_error and "gpu:spend" in paid.content[0].text
            run = (await c.call_tool("launch_run", {"name": "b", "config": {"max_steps": 10}})).structured_content
            assert run["team"] == "nlp"

        alice = await token("alice", "runs:read runs:write gpu:spend admin")
        async with Client(streamable_http_client(url + "/mcp", http_client=bearer(alice))) as c:
            assert "set_budget" not in {t.name for t in (await c.list_tools()).tools}  # admin was not granted
            assert (await c.call_tool("get_run", {"run_id": run["id"]})).is_error  # bob's run

        root = await token("root", "runs:read admin")
        async with Client(streamable_http_client(url + "/mcp", http_client=bearer(root))) as c:
            assert (await c.call_tool("get_run", {"run_id": run["id"]})).structured_content["id"] == run["id"]
