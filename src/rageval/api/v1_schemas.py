"""Request schemas for the machine-facing /v1 API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from rageval.platform.model_profiles import ModelRole
from rageval.platform.models import ModelsConfig


class SystemRegisterRequest(BaseModel):
    id: str
    name: str
    kind: Literal["local", "http"]
    config: dict[str, Any] = Field(default_factory=dict)
    capabilities: tuple[str, ...] = ("retrieve", "generate")
    description: str = ""


class DatasetRegisterRequest(BaseModel):
    path: str
    id: str
    name: str = ""
    version: str = "1.0"
    description: str = ""
    corpus: str = ""


class ExperimentRunRequest(BaseModel):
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
    models: ModelsConfig | dict[str, Any] | None = None
    project_id: str = ""


class ModelRegisterRequest(BaseModel):
    id: str
    role: ModelRole
    spec: dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    project_id: str = ""
    overwrite: bool = False
    check_env: bool = True


class CompareRequest(BaseModel):
    baseline_id: str
    candidate_id: str


class DecisionRequest(BaseModel):
    experiment_ids: list[str]
    rubric_path: str = ""
    project_id: str = ""


class JudgeRunRequest(BaseModel):
    project_id: str = ""
