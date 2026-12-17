"""Who is calling, and what they may do.

gpuops is an OAuth 2.1 resource server. It never issues tokens; an authorization
server such as Keycloak does. `JWTVerifier` checks a bearer token's signature,
issuer, audience and expiry against the issuer's published keys, then gpuops maps
its scopes onto tools:

    runs:read   read runs, metrics, logs, estimates and the caller's budget
    runs:write  launch, cancel and roll back the caller's own runs
    gpu:spend   launch on a resource class that costs money
    admin       everything above, on anyone's runs, plus setting budgets

Over stdio there is no token: the person at the terminal is `local` and holds
every scope.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import anyio
import jwt
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken, TokenVerifier

READ = "runs:read"
WRITE = "runs:write"
SPEND = "gpu:spend"
ADMIN = "admin"
ALL_SCOPES = frozenset({READ, WRITE, SPEND, ADMIN})


@dataclass(frozen=True)
class Principal:
    subject: str
    scopes: frozenset[str]
    team: str | None = None

    def has(self, scope: str) -> bool:
        return ADMIN in self.scopes or scope in self.scopes

    @property
    def admin(self) -> bool:
        return ADMIN in self.scopes


LOCAL = Principal(subject="local", scopes=ALL_SCOPES)


class AccessDenied(PermissionError):
    """The caller is authenticated but lacks a scope or does not own the run."""


def principal_from_token(token: AccessToken) -> Principal:
    claims = token.claims or {}
    return Principal(
        subject=token.subject or token.client_id,
        scopes=frozenset(token.scopes),
        team=_team(claims),
    )


def current_principal() -> Principal:
    """The caller of the request being handled. `LOCAL` when there is no token (stdio)."""
    token = get_access_token()
    return LOCAL if token is None else principal_from_token(token)


def _team(claims: Mapping[str, Any]) -> str | None:
    """A `team` claim if the issuer sets one, else the first group (Keycloak puts groups as paths)."""
    if isinstance(team := claims.get("team"), str) and team:
        return team
    groups = claims.get("groups")
    if isinstance(groups, list) and groups and isinstance(groups[0], str):
        return groups[0].strip("/").split("/")[-1] or None
    return None


def _scopes(claims: Mapping[str, Any]) -> list[str]:
    raw = claims.get("scope") or claims.get("scp") or ""
    items: Iterable[str] = raw.split() if isinstance(raw, str) else raw
    return [s for s in items if s in ALL_SCOPES]


class JWTVerifier(TokenVerifier):
    """Verifies signed JWT access tokens against an issuer's JWKS.

    Only asymmetric algorithms are accepted, so a token signed with the public key
    as an HMAC secret is rejected. Keys are fetched lazily and cached by PyJWT.
    """

    def __init__(
        self,
        *,
        issuer: str,
        audience: str,
        jwks_url: str | None = None,
        jwks: dict[str, Any] | None = None,
        algorithms: tuple[str, ...] = ("RS256", "ES256", "PS256"),
        leeway: float = 30.0,
    ) -> None:
        self.issuer = issuer.rstrip("/")
        self.audience = audience
        self.algorithms = list(algorithms)
        self.leeway = leeway
        if jwks is not None:
            self._keys = jwt.PyJWKSet.from_dict(jwks)
            self._client = None
        else:
            url = jwks_url or f"{self.issuer}/protocol/openid-connect/certs"
            self._keys = None
            self._client = jwt.PyJWKClient(url, cache_keys=True, lifespan=600)

    def _signing_key(self, token: str) -> Any:
        if self._client is not None:
            return self._client.get_signing_key_from_jwt(token).key
        kid = jwt.get_unverified_header(token).get("kid")
        assert self._keys is not None
        for key in self._keys.keys:
            if kid is None or key.key_id == kid:
                return key.key
        raise jwt.InvalidKeyError(f"no key with kid {kid!r}")

    def verify(self, token: str) -> AccessToken | None:
        try:
            claims = jwt.decode(
                token,
                self._signing_key(token),
                algorithms=self.algorithms,
                audience=self.audience,
                issuer=self.issuer,
                leeway=self.leeway,
                options={"require": ["exp", "iat", "iss", "aud", "sub"]},
            )
        except (jwt.PyJWTError, jwt.PyJWKClientError):
            return None
        return AccessToken(
            token=token,
            client_id=str(claims.get("azp") or claims.get("client_id") or ""),
            scopes=_scopes(claims),
            expires_at=int(claims["exp"]),
            subject=str(claims["sub"]),
            claims={"iss": claims["iss"], "team": _team(claims)},
        )

    async def verify_token(self, token: str) -> AccessToken | None:
        # Fetching keys is blocking I/O, so keep it off the event loop.
        result = await anyio.to_thread.run_sync(self.verify, token)
        if result is not None and result.expires_at is not None and result.expires_at < time.time() - self.leeway:
            return None
        return result
