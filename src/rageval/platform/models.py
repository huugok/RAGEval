"""Typed contracts for the agent-facing evaluation platform."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import parse_qsl, urlsplit

from pydantic import BaseModel, Field, field_validator, model_validator

from rageval.judge_prompt import DEFAULT_JUDGE_PROMPT, JUDGE_PROMPT_VERSION

Severity = Literal["critical", "high", "medium", "low", "info"]
SystemKind = Literal["local", "http"]

_SECRET_KEYS = ("api_key", "password", "token", "secret", "authorization")


def _validate_credential_keys(value: Any, *, allow_env_refs: bool) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            name = str(key).casefold()
            credential_key = any(secret in name for secret in _SECRET_KEYS)
            if credential_key and not (allow_env_refs and name.endswith("_env")):
                raise ValueError(
                    "credentials must be referenced by an environment variable, "
                    "never stored in configuration"
                )
            if (
                credential_key
                and allow_env_refs
                and (not isinstance(nested, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", nested))
            ):
                raise ValueError("credential environment references must be variable names")
            if (
                isinstance(nested, str)
                and (name.endswith("_url") or name == "base_url")
                and _url_contains_credentials(nested)
            ):
                raise ValueError("URLs must not embed credentials")
            _validate_credential_keys(nested, allow_env_refs=allow_env_refs)
    elif isinstance(value, list):
        for nested in value:
            _validate_credential_keys(nested, allow_env_refs=allow_env_refs)


def _url_contains_credentials(value: str) -> bool:
    parsed = urlsplit(value)
    if parsed.username is not None or parsed.password is not None:
        return True
    return any(
        any(secret in key.casefold() for secret in _SECRET_KEYS)
        for key, _ in parse_qsl(parsed.query, keep_blank_values=True)
    )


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
        _validate_credential_keys(value, allow_env_refs=True)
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
    corpus_source: str = ""
    intents: tuple[str, ...] = ()
    registered_at: str = Field(default_factory=utc_now)


class ModelSpec(BaseModel):
    """A model candidate. Credentials are referenced, never embedded."""

    provider: str
    model: str
    base_url: str = ""
    api_key_env: str = ""
    family: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    prompt_template: str = ""
    max_tokens: int = Field(default=0, ge=0)
    retries: int = Field(default=0, ge=0, le=5)
    input_price_per_1k: float = Field(default=0.0, ge=0.0)
    output_price_per_1k: float = Field(default=0.0, ge=0.0)

    @field_validator("api_key_env")
    @classmethod
    def env_name_only(cls, value: str) -> str:
        if value and not re.fullmatch(r"[A-Z][A-Z0-9_]*", value):
            raise ValueError("api_key_env must be an environment variable name")
        return value

    @field_validator("base_url")
    @classmethod
    def no_credentials_in_base_url(cls, value: str) -> str:
        if value and _url_contains_credentials(value):
            raise ValueError("base_url must not embed credentials")
        return value

    @field_validator("parameters")
    @classmethod
    def no_credentials(cls, value: dict[str, Any]) -> dict[str, Any]:
        _validate_credential_keys(value, allow_env_refs=False)
        return value

    @property
    def fingerprint(self) -> str:
        return digest(self.model_dump_json())


class ModelsConfig(BaseModel):
    """All model choices that can change a score."""

    llm: ModelSpec = Field(
        default_factory=lambda: ModelSpec(provider="extractive", model="extractive-v1")
    )
    embedding: ModelSpec = Field(
        default_factory=lambda: ModelSpec(provider="hashing", model="local-hashing-v1")
    )
    reranker: ModelSpec = Field(
        default_factory=lambda: ModelSpec(provider="lexical", model="lexical-v1")
    )
    judge: ModelSpec = Field(
        default_factory=lambda: ModelSpec(provider="disabled", model="disabled")
    )
    judges: list[ModelSpec] = Field(default_factory=list)
    prompt_hash: str = ""
    judge_hash: str = ""
    rubric_hash: str = ""

    @property
    def effective_judges(self) -> list[ModelSpec]:
        if self.judges:
            return [item for item in self.judges if item.provider != "disabled"]
        if self.judge.provider != "disabled":
            return [self.judge]
        return []

    @staticmethod
    def _validate_judge_spec(spec: ModelSpec) -> str:
        if spec.provider not in {"disabled", "openai-compatible", "claude-cli"}:
            raise ValueError("judge provider must be disabled, openai-compatible, or claude-cli")
        if spec.provider == "openai-compatible" and not spec.base_url:
            raise ValueError("openai-compatible judge requires base_url")
        if spec.provider == "claude-cli" and spec.api_key_env:
            raise ValueError("claude-cli judge uses the subscription, not an API key")
        temp = spec.parameters.get("temperature", 0)
        if temp is not None and temp != 0:
            raise ValueError("judge temperature must be 0 or null")
        if spec.prompt_template and "{{INPUT_JSON}}" not in spec.prompt_template:
            raise ValueError("judge prompt_template must include {{INPUT_JSON}}")
        if spec.provider == "disabled":
            return ""
        prompt_hash = digest(spec.prompt_template or DEFAULT_JUDGE_PROMPT)
        return digest(f"{JUDGE_PROMPT_VERSION}|{spec.fingerprint}|{prompt_hash}")

    @model_validator(mode="after")
    def hash_prompt(self) -> ModelsConfig:
        if not self.prompt_hash and self.llm.prompt_template:
            self.prompt_hash = digest(self.llm.prompt_template)
        if self.llm.prompt_template and (
            "{{QUESTION}}" not in self.llm.prompt_template
            or "{{EVIDENCE}}" not in self.llm.prompt_template
        ):
            raise ValueError("LLM prompt_template must include {{QUESTION}} and {{EVIDENCE}}")
        single_hash = self._validate_judge_spec(self.judge)
        panel_hashes = [self._validate_judge_spec(item) for item in self.judges]
        if not self.judge_hash:
            if self.judges:
                active_hashes = [item for item in panel_hashes if item]
                if active_hashes:
                    self.judge_hash = digest("|".join(active_hashes))
            elif single_hash:
                self.judge_hash = single_hash
        return self


class ExperimentConfig(BaseModel):
    """Everything needed to reproduce an experiment, including model identity."""

    system_id: str
    dataset_id: str
    top_k: int = Field(default=10, ge=1, le=100)
    gold_span_overlap: float = Field(default=0.6, ge=0.0, le=1.0)
    comparison_mode: Literal["end_to_end", "fixed_retrieval", "gold_context"] = "end_to_end"
    retrieval_system_id: str = ""
    retrieval_mode: Literal["lexical", "semantic", "hybrid"] = "hybrid"
    reranker: Literal["none", "lexical", "cohere", "cross_encoder", "http"] = "lexical"
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    min_rerank_score: float = Field(default=0.0, ge=0.0, le=1.0)
    repetitions: int = Field(default=1, ge=1, le=10)
    filters: dict[str, str] = Field(default_factory=dict)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    dataset_checksum: str = ""
    code_version: str = "0.2.0"
    git_sha: str = ""
    dataset_version: str = "1.0"
    system_version: str = "1.0"

    @field_validator("filters")
    @classmethod
    def canonical_filters(cls, value: dict[str, str]) -> dict[str, str]:
        return dict(sorted(value.items()))

    @property
    def experiment_id(self) -> str:
        """Stable hash of every artifact that can influence the score."""
        payload = self.model_dump_json(exclude={"dataset_version"})
        return digest(payload)[:16]


class CaseResult(BaseModel):
    """Result of one dataset case inside an experiment."""

    case_id: str
    repetition: int = 0
    query: str
    intent: str = ""
    answerable: bool = True
    expected_behavior: str = "answer"
    retrieved_ids: list[str] = Field(default_factory=list)
    relevant_ids: list[str] = Field(default_factory=list)
    relevance_method: str = ""
    recall_at_k: float = 0.0
    precision_at_k: float = 0.0
    mrr: float = 0.0
    ndcg_at_k: float = 0.0
    pre_rerank_recall_at_k: float | None = None
    pre_rerank_ndcg_at_k: float | None = None
    rerank_ndcg_gain: float | None = None
    faithfulness: float = 0.0
    answer_relevance: float = 0.0
    required_fact_count: int = 0
    required_facts_recall: float = 0.0
    forbidden_claims_rate: float = 0.0
    citation_correctness: float = 0.0
    citation_format_rate: float = 0.0
    behavior_observed: str = ""
    behavior_accuracy: float = 0.0
    language: str = ""
    answer_length: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    abstained: bool = False
    abstention_correct: bool = False
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    answer_text: str = ""
    citations: list[str] = Field(default_factory=list)
    evidence: list[dict[str, Any]] = Field(default_factory=list)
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
    statistical_deltas: dict[str, dict[str, Any]] = Field(default_factory=dict)
    case_outcomes: dict[str, int] = Field(default_factory=dict)
    by_intent: dict[str, dict[str, float]] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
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
