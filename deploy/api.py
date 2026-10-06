"""Production FastAPI service wrapping the RAG security validator.

Run locally::

    pip install ".[api]"
    uvicorn deploy.api:app --host 0.0.0.0 --port 8000

Endpoints
---------
- ``GET  /health``            liveness/readiness probe
- ``GET  /version``           package version
- ``POST /validate/prompt``   low-latency prompt validation
- ``POST /validate/document`` chunked document validation (non-blocking)
- ``GET  /metrics``           Prometheus text exposition

Environment variables
----------------------
- ``RAG_VALIDATOR_SEMANTIC``       set to ``1`` to enable the semantic layer.
- ``RAG_VALIDATOR_RULES``          override the rules YAML path.
- ``RAG_VALIDATOR_SIGNATURES``     override the semantic signatures YAML path.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from functools import lru_cache

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from rag_validator import (
    RAGValidator,
    __version__,
    default_rules_path,
    default_signatures_path,
)


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_validator() -> RAGValidator:
    """Build the shared validator once and reuse it across requests."""
    semantic = _env_flag("RAG_VALIDATOR_SEMANTIC")
    return RAGValidator(
        rules_path=os.getenv("RAG_VALIDATOR_RULES") or default_rules_path(),
        semantic_signatures_path=(
            os.getenv("RAG_VALIDATOR_SIGNATURES") or default_signatures_path()
        ),
        semantic_enabled=semantic,
        semantic_check_in_prompt=semantic,
        semantic_check_in_document=semantic,
        semantic_fail_closed=False,
    )


class ValidateRequest(BaseModel):
    text: str = Field(..., description="Untrusted text to validate.")


app = FastAPI(
    title="RAG Security Validator API",
    version=__version__,
    description="Blocks prompt injection, jailbreaks and obfuscated/encoded "
    "payloads before they reach your RAG pipeline.",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/version")
def version() -> dict:
    return {"version": __version__}


@app.post("/validate/prompt")
def validate_prompt(payload: ValidateRequest) -> dict:
    result = get_validator().validate_prompt(payload.text)
    return asdict(result)


@app.post("/validate/document")
async def validate_document(payload: ValidateRequest) -> dict:
    result = await get_validator().validate_document_non_blocking(payload.text)
    return asdict(result)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    return get_validator().render_prometheus_metrics()
