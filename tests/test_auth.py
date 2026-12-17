"""Bearer tokens: the verifier, and the whole HTTP path with real signed JWTs."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import time
from collections.abc import AsyncIterator
from dataclasses import replace

import anyio
import httpx2
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from gpuops.auth import JWTVerifier, principal_from_token
from gpuops.server import App, InsecureBind, serve_http

from .conftest import free_port

ISSUER = "https://sso.example.test/realms/gpuops"
AUDIENCE = "gpuops"


@pytest.fixture(scope="module")
def keypair():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    public.update(kid="k1", use="sig", alg="RS256")
    return key, {"keys": [public]}


@pytest.fixture
def verifier(keypair) -> JWTVerifier:
    return JWTVerifier(issuer=ISSUER, audience=AUDIENCE, jwks=keypair[1])


def mint(key, *, kid: str = "k1", alg: str = "RS256", **overrides) -> str:
    now = int(time.time())
    claims = {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "sub": "alice",
        "azp": "claude",
        "iat": now,
        "exp": now + 300,
        "scope": "openid runs:read runs:write",
        "groups": ["/vision"],
    }
    claims.update(overrides)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, key, algorithm=alg, headers={"kid": kid})


def test_a_good_token_maps_to_a_principal(keypair, verifier):
    token = verifier.verify(mint(keypair[0]))
    assert token is not None
    assert token.subject == "alice" and token.client_id == "claude"
    assert token.scopes == ["runs:read", "runs:write"]  # openid is not ours, so dropped
    who = principal_from_token(token)
    assert who.team == "vision" and not who.admin


def test_scp_list_and_team_claim_are_understood(keypair, verifier):
    token = verifier.verify(mint(keypair[0], scope=None, scp=["gpu:spend"], team="nlp"))
    assert token is not None
    who = principal_from_token(token)
    assert who.scopes == {"gpu:spend"} and who.team == "nlp"


@pytest.mark.parametrize(
    "overrides",
    [
        {"aud": "someone-else"},
        {"iss": "https://evil.example.test"},
        {"exp": int(time.time()) - 3600},
        {"sub": None},
        {"exp": None},
    ],
    ids=["audience", "issuer", "expired", "no-subject", "no-expiry"],
)
def test_bad_claims_are_refused(keypair, verifier, overrides):
    assert verifier.verify(mint(keypair[0], **overrides)) is None


def test_another_key_is_refused(keypair, verifier):
    stranger = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    assert verifier.verify(mint(stranger)) is None
    assert verifier.verify(mint(keypair[0], kid="unknown")) is None


def _b64(obj: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()


def test_symmetric_and_unsigned_tokens_are_refused(keypair, verifier):
    now = int(time.time())
    claims = {"iss": ISSUER, "aud": AUDIENCE, "sub": "alice", "iat": now, "exp": now + 300, "scope": "admin"}
    # The classic confusion attack: sign with HMAC using the public key as the secret.
    # PyJWT refuses to build that token, so build it by hand.
    secret = json.dumps(keypair[1]["keys"][0]).encode()
    head = _b64({"alg": "HS256", "typ": "JWT", "kid": "k1"})
    body = _b64(claims)
    sig = base64.urlsafe_b64encode(hmac.new(secret, f"{head}.{body}".encode(), hashlib.sha256).digest())
    assert verifier.verify(f"{head}.{body}.{sig.rstrip(b'=').decode()}") is None
    unsigned = jwt.encode(claims, None, algorithm="none", headers={"kid": "k1"})
    assert verifier.verify(unsigned) is None
    assert verifier.verify("not a jwt") is None


# -- over HTTP -----------------------------------------------------------------


@contextlib.asynccontextmanager
async def running(app: App, port: int) -> AsyncIterator[str]:
    async with anyio.create_task_group() as tg:
        tg.start_soon(lambda: serve_http(app, "127.0.0.1", port, log_level="warning"))
        url = f"http://127.0.0.1:{port}"
        async with httpx2.AsyncClient() as http:
            for _ in range(200):
                with contextlib.suppress(httpx2.TransportError):
                    await http.get(url + "/mcp")
                    break
                await anyio.sleep(0.05)
        try:
            yield url
        finally:
            tg.cancel_scope.cancel()


def bearer(token: str) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(headers={"Authorization": f"Bearer {token}"}, timeout=10)


@pytest.mark.anyio
async def test_http_with_sign_in(keypair, verifier, settings, fake_backend, tmp_path):
    port = free_port()
    keyed = replace(
        settings,
        auth_issuer=ISSUER,
        public_url=f"http://127.0.0.1:{port}/mcp",
        sweep_seconds=0.2,
    )
    app = App(keyed, backend=fake_backend, token_verifier=verifier)
    async with running(app, port) as url:
        async with httpx2.AsyncClient() as http:
            # No token: 401, pointing at where to learn how to get one.
            anon = await http.post(url + "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            assert anon.status_code == 401
            assert "resource_metadata" in anon.headers.get("www-authenticate", "")
            meta = (await http.get(url + "/.well-known/oauth-protected-resource/mcp")).json()
            assert meta["authorization_servers"] == [ISSUER]
            # Ingest keeps its own per-run tokens and is not behind OAuth.
            ingest = await http.post(url + "/v1/runs/run-x/metrics", json={"points": []})
            assert ingest.status_code == 401  # refused by the ingest token check, not OAuth
            assert "resource_metadata" not in ingest.headers.get("www-authenticate", "")

        reader = mint(keypair[0], sub="viewer", scope="runs:read")
        async with Client(streamable_http_client(url + "/mcp", http_client=bearer(reader))) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert "get_run" in names and "launch_run" not in names
            assert (await c.call_tool("launch_run", {"name": "x"})).is_error

        writer = mint(keypair[0], sub="alice")
        async with Client(streamable_http_client(url + "/mcp", http_client=bearer(writer))) as c:
            run = (await c.call_tool("launch_run", {"name": "a", "config": {"max_steps": 20}})).structured_content
            assert run["owner"] == "alice" and run["team"] == "vision"

        forged = mint(rsa.generate_private_key(public_exponent=65537, key_size=2048), scope="admin")
        async with httpx2.AsyncClient() as http:
            bad = await http.post(
                url + "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                headers={"Authorization": f"Bearer {forged}"},
            )
            assert bad.status_code == 401

        # The sweeper settles runs in the background.
        fake_backend.finish(run["id"])
        await anyio.sleep(0.6)
        assert app.store.get_run(run["id"]).status.value == "succeeded"


@pytest.mark.anyio
async def test_no_sign_in_beyond_localhost_is_refused(settings, fake_backend):
    app = App(settings, backend=fake_backend)
    with pytest.raises(InsecureBind):
        await serve_http(app, "0.0.0.0", free_port())
