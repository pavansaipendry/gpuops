"""Per-run ingest tokens.

A training job gets a token that lets it write metrics and checkpoint manifests
for its own run and nothing else. The token is an HMAC of the run id, so the
server can check it without storing it.
"""

from __future__ import annotations

import hashlib
import hmac


def ingest_token(secret: str, run_id: str) -> str:
    return hmac.new(secret.encode(), f"ingest:{run_id}".encode(), hashlib.sha256).hexdigest()


def verify_ingest_token(secret: str, run_id: str, token: str) -> bool:
    return hmac.compare_digest(ingest_token(secret, run_id), token)
