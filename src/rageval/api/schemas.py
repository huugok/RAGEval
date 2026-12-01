"""HTTP request/response schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from rageval.domain import Answer, QueryFilters


class QueryRequest(BaseModel):
    query: str
    top_k: int | None = Field(default=None, ge=1)
    mode: Literal["lexical", "semantic", "hybrid"] | None = None
    filters: QueryFilters | None = None

    @field_validator("query")
    @classmethod
    def non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be empty")
        return value


class IngestRequest(BaseModel):
    source_dir: str
    prune: bool = False


class EvaluateRequest(BaseModel):
    dataset: str = "datasets/golden/queries.jsonl"
    corpus_dir: str = "datasets/golden/documents"
    top_k: int | None = Field(default=None, ge=1)
    mode: Literal["lexical", "semantic", "hybrid"] | None = None


class JobStatus(BaseModel):
    job_id: str
    status: Literal["pending", "running", "completed", "failed"]
    result: dict[str, Any] | None = None
    error: str = ""


class HealthResponse(BaseModel):
    status: str
    config: dict[str, object]
    index: dict[str, object]


__all__ = [
    "Answer",
    "EvaluateRequest",
    "HealthResponse",
    "IngestRequest",
    "JobStatus",
    "QueryRequest",
]
