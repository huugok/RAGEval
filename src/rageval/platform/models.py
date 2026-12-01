"""Typed contracts for the agent-facing evaluation platform."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Severity = Literal["critical", "high", "medium", "low", "info"]
SystemKind = Literal["local", "http"]

_SECRET_KEYS = ("api_key", "password", "token", "secret", "authorization")


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class SystemSpec(BaseModel):
    """A registered RAG system behind a typed adapter."""

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    name: str
    kind: SystemKind
    description: str = ""
    version: str = "1.0"
    config: dict[str, Any] = Field(default_factory=dict)
    capabilities: tuple[str, ...] = ("retrieve", "generate")
    registered_at: str = Field(default_factory=utc_now)

    @field_validator("config")
    @classmethod
    def no_inline_credentials(cls, value: dict[str, Any]) -> dict[str, Any]:
        for key in value:
            if any(secret in key.casefold() for secret in _SECRET_KEYS):
                raise ValueError(
                    "credentials must be referenced by environment variable "
                    "(use api_key_env), never stored in system config"
                )
        return value

    @model_validator(mode="after")
    def http_requires_urls(self) -> SystemSpec:
        if self.kind == "http" and (
            not self.config.get("retrieve_url") or not self.config.get("generate_url")
        ):
            raise ValueError("http systems require retrieve_url and generate_url")
        return self


class DatasetSpec(BaseModel):
    """A registered, immutable evaluation dataset."""

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    name: str
    version: str = "1.0"
    path: str
    checksum: str
    case_count: int = 0
    description: str = ""
    intents: tuple[str, ...] = ()
    registered_at: str = Field(default_factory=utc_now)


class ExperimentConfig(BaseModel):
    """Everything needed to reproduce an experiment."""

    system_id: str
    dataset_id: str
    top_k: int = Field(default=10, ge=1, le=100)
    retrieval_mode: Literal["lexical", "semantic", "hybrid"] = "hybrid"
    reranker: Literal["none", "lexical", "cohere"] = "lexical"
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    min_rerank_score: float = Field(default=0.0, ge=0.0, le=1.0)
    repetitions: int = Field(default=1, ge=1, le=10)
    filters: dict[str, str] = Field(default_factory=dict)
    dataset_version: str = "1.0"
    system_version: str = "1.0"

    @property
    def experiment_id(self) -> str:
        payload = self.model_dump_json(exclude={"dataset_version", "system_version"})
        return digest(payload)[:16]


class CaseResult(BaseModel):
    """Result of one dataset case inside an experiment."""

    case_id: str
    query: str
    intent: str = ""
    answerable: bool = True
    retrieved_ids: list[str] = Field(default_factory=list)
    relevant_ids: list[str] = Field(default_factory=list)
    recall_at_k: float = 0.0
    precision_at_k: float = 0.0
    mrr: float = 0.0
    ndcg_at_k: float = 0.0
    faithfulness: float = 0.0
    answer_relevance: float = 0.0
    citation_correctness: float = 0.0
    abstained: bool = False
    abstention_correct: bool = False
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    answer_text: str = ""
    citations: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class ExperimentResult(BaseModel):
    """Complete, machine-readable result of an experiment."""

    experiment_id: str
    config: ExperimentConfig
    status: Literal["completed", "partial", "failed"] = "completed"
    generated_at: str = Field(default_factory=utc_now)
    duration_ms: float = 0.0
    metrics: dict[str, float] = Field(default_factory=dict)
    cases: list[CaseResult] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)


class ComparisonResult(BaseModel):
    """Diff of two experiments on the same dataset."""

    baseline_id: str
    candidate_id: str
    deltas: dict[str, float] = Field(default_factory=dict)
    improvements: list[str] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
    generated_at: str = Field(default_factory=utc_now)


class RecommendedAction(BaseModel):
    """A concrete optimization step an agent can apply."""

    action_id: str
    description: str
    config_path: str
    suggested_value: str
    expected_effect: str
    priority: int = Field(default=3, ge=1, le=5)


class Finding(BaseModel):
    """An evidence-backed diagnosis of a measured weakness."""

    code: str
    severity: Severity
    title: str
    detail: str
    metric_values: dict[str, float] = Field(default_factory=dict)
    case_ids: list[str] = Field(default_factory=list)
    recommended_actions: list[RecommendedAction] = Field(default_factory=list)


class FeedbackReport(BaseModel):
    """Prioritized, actionable feedback for a coding agent."""

    experiment_id: str
    generated_at: str = Field(default_factory=utc_now)
    summary: str
    findings: list[Finding] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)


class HealthStatus(BaseModel):
    """Normalized health output from an adapter."""

    healthy: bool
    details: dict[str, str] = Field(default_factory=dict)


class PlatformError(BaseModel):
    """Stable error object for machine clients."""

    code: str
    message: str
    suggestion: str = ""
    status_code: int = 400
