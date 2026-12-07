"""HTTP adapter for arbitrary RAG systems with a JSON API."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

import httpx

from rageval.logging import get_logger
from rageval.platform.adapters.base import GeneratedOutput, RetrievedItem
from rageval.platform.models import (
    ExperimentConfig,
    HealthStatus,
    ModelsConfig,
    ModelSpec,
    SystemSpec,
)

logger = get_logger(__name__)


def _validate_http_url(url: str, label: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{label} must be an http or https URL")
    if parsed.username or parsed.password:
        raise ValueError(f"{label} must not embed credentials")
    return url


class HTTPSystemAdapter:
    """Evaluates any RAG system exposing retrieve/generate JSON endpoints.

    Expected request/response shapes are documented in docs/AGENT_INTERFACE.md.
    Credentials are read from the environment variable named by ``api_key_env``.
    """

    kind = "http"

    def __init__(self, spec: SystemSpec) -> None:
        self.spec = spec
        self.config = spec.config
        self._experiment: ExperimentConfig | None = None
        self.timeout = float(self.config.get("timeout_seconds", 30))
        self.retries = int(self.config.get("retries", 2))
        _validate_http_url(str(self.config.get("retrieve_url", "")), "retrieve_url")
        _validate_http_url(str(self.config.get("generate_url", "")), "generate_url")
        if self.config.get("health_url"):
            _validate_http_url(str(self.config["health_url"]), "health_url")

    def configure(self, config: ExperimentConfig) -> None:
        defaults = ModelsConfig()
        has_model_overrides = any(
            getattr(config.models, name) != getattr(defaults, name)
            for name in ("llm", "embedding", "reranker")
        )
        if has_model_overrides and "model_override" not in self.spec.capabilities:
            raise ValueError(
                "HTTP system must advertise the 'model_override' capability "
                "to run non-default model specs"
            )
        self._experiment = config

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        env_name = str(self.config.get("api_key_env", ""))
        if env_name:
            key = os.environ.get(env_name, "")
            if not key:
                raise ValueError(f"configured credential env var {env_name} is empty")
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _model_overrides(self) -> dict[str, dict[str, Any]]:
        if self._experiment is None:
            return {}
        defaults = ModelsConfig()
        configured = self._experiment.models
        overrides: dict[str, dict[str, Any]] = {}
        for name in ("llm", "embedding", "reranker"):
            spec = getattr(configured, name)
            if spec == getattr(defaults, name):
                continue
            overrides[name] = self._public_model_spec(spec)
        return overrides

    @staticmethod
    def _public_model_spec(spec: ModelSpec) -> dict[str, Any]:
        return spec.model_dump(
            mode="json",
            exclude={
                "api_key_env",
                "family",
                "input_price_per_1k",
                "output_price_per_1k",
            },
        )

    def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(url, headers=self._headers(), json=payload)
                    response.raise_for_status()
                payload_out = response.json()
                if not isinstance(payload_out, dict):
                    raise ValueError("adapter response must be a JSON object")
                return payload_out
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "adapter request failed",
                    attempt=attempt + 1,
                    error=str(exc)[:200],
                )
                if attempt < self.retries:
                    time.sleep(0.1 * (attempt + 1))
        raise RuntimeError(
            f"adapter request failed after {self.retries + 1} attempts: {last_error}"
        )

    def retrieve(
        self, query: str, top_k: int, filters: dict[str, str] | None = None
    ) -> list[RetrievedItem]:
        payload: dict[str, Any] = {
            "query": query,
            "top_k": top_k,
            "filters": filters or {},
        }
        model_overrides = self._model_overrides()
        if model_overrides:
            payload["models"] = model_overrides
        payload = self._post(
            str(self.config["retrieve_url"]),
            payload,
        )
        results = payload.get("results", [])
        if not isinstance(results, list):
            raise ValueError("adapter retrieve response requires a 'results' list")
        items: list[RetrievedItem] = []
        for entry in results:
            if not isinstance(entry, dict) or not str(entry.get("chunk_id", "")):
                raise ValueError("each retrieved item requires a chunk_id")
            items.append(
                RetrievedItem(
                    chunk_id=str(entry["chunk_id"]),
                    text=str(entry.get("text", "")),
                    score=float(entry.get("score", 0.0)),
                    document_id=str(entry.get("document_id", "")),
                    source_uri=str(entry.get("source_uri", "")),
                    metadata={
                        str(key): str(value)
                        for key, value in dict(entry.get("metadata", {})).items()
                    },
                )
            )
        return items

    def generate(self, query: str, evidence: Sequence[RetrievedItem]) -> GeneratedOutput:
        payload: dict[str, Any] = {
            "query": query,
            "evidence": [
                {
                    "chunk_id": item.chunk_id,
                    "text": item.text,
                    "document_id": item.document_id,
                    "score": item.score,
                }
                for item in evidence
            ],
        }
        model_overrides = self._model_overrides()
        if model_overrides:
            payload["models"] = model_overrides
        payload = self._post(
            str(self.config["generate_url"]),
            payload,
        )
        usage = dict(payload.get("usage", {}))
        return GeneratedOutput(
            text=str(payload.get("text", "")),
            citations=tuple(str(value) for value in payload.get("citations", [])),
            confidence=float(payload.get("confidence", 0.0)),
            abstained=bool(payload.get("abstained", False)),
            tokens_in=int(usage.get("prompt_tokens", 0)),
            tokens_out=int(usage.get("completion_tokens", 0)),
            cost_usd=float(usage.get("cost_usd", 0.0)),
            provider=str(payload.get("provider", "http")),
        )

    def health(self) -> HealthStatus:
        health_url = self.config.get("health_url")
        if not health_url:
            return HealthStatus(
                healthy=True,
                details={
                    "retrieve_url": str(self.config["retrieve_url"]),
                    "mode": "endpoint-check",
                },
            )
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.get(str(health_url))
                response.raise_for_status()
            return HealthStatus(healthy=True, details={"health_url": str(health_url)})
        except httpx.HTTPError as exc:
            return HealthStatus(healthy=False, details={"error": str(exc)[:200]})


def make_http_adapter(spec: SystemSpec) -> HTTPSystemAdapter:
    if spec.kind != "http":
        raise ValueError(f"expected an http system, got {spec.kind}")
    return HTTPSystemAdapter(spec)
