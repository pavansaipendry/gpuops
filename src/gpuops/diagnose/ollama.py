"""The fine-tuned diagnostician, served by Ollama.

The model answers in free text and pydantic checks the answer against the
Diagnosis model. Ollama's JSON-schema `format` is off by default: with it on
at /api/chat, the fine-tune called 6 of 24 test windows wrong that it gets right
without it, or with the same schema at /api/generate
(training/modal_app.py::ollama_check). The fine-tune writes valid JSON on its own.
Anything that goes wrong raises DiagnoserError so the caller can fall back.
"""

from __future__ import annotations

import os
from typing import Protocol

import httpx
from pydantic import ValidationError

from .schema import Diagnosis, DiagnosisInput, diagnosis_json_schema
from .window import SYSTEM_PROMPT, render


class DiagnoserError(RuntimeError):
    pass


def modal_proxy_headers() -> dict[str, str]:
    """Proxy-auth headers for an Ollama served on Modal with requires_proxy_auth.

    Read from GPUOPS_OLLAMA_MODAL_KEY and GPUOPS_OLLAMA_MODAL_SECRET in your shell,
    so the token never sits in a config file. Empty when they are not set.
    """
    key, secret = os.environ.get("GPUOPS_OLLAMA_MODAL_KEY"), os.environ.get("GPUOPS_OLLAMA_MODAL_SECRET")
    return {"Modal-Key": key, "Modal-Secret": secret} if key and secret else {}


class Diagnoser(Protocol):
    name: str

    def diagnose(self, inp: DiagnosisInput) -> Diagnosis: ...


class OllamaDiagnoser:
    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:11434",
        *,
        timeout: float = 120.0,
        num_ctx: int = 4096,
        transport: httpx.BaseTransport | None = None,
        headers: dict[str, str] | None = None,
        schema: bool = False,
    ) -> None:
        self.model = model
        self.name = f"ollama:{model}"
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx
        self.schema = schema
        self._http = httpx.Client(timeout=timeout, transport=transport, headers=headers or {})

    def diagnose(self, inp: DiagnosisInput) -> Diagnosis:
        body: dict = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": self.num_ctx},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": render(inp)},
            ],
        }
        if self.schema:
            body["format"] = diagnosis_json_schema()
        try:
            resp = self._http.post(f"{self.base_url}/api/chat", json=body)
        except httpx.HTTPError as exc:
            raise DiagnoserError(f"could not reach Ollama at {self.base_url}: {exc}") from exc
        if resp.status_code != 200:
            raise DiagnoserError(f"Ollama answered {resp.status_code}: {resp.text[:200]}")
        try:
            content = resp.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise DiagnoserError("Ollama's reply had no message content") from exc
        try:
            return Diagnosis.model_validate_json(content)
        except ValidationError as exc:
            raise DiagnoserError(f"the model's answer did not match the schema: {exc.errors()[0]['msg']}") from exc
