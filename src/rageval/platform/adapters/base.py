"""Adapter protocol and normalized result types."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from rageval.platform.models import ExperimentConfig, HealthStatus


@dataclass(frozen=True, slots=True)
class RetrievedItem:
    """One normalized retrieval result from any RAG system."""

    chunk_id: str
    text: str
    score: float = 0.0
    document_id: str = ""
    source_uri: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GeneratedOutput:
    """One normalized generation result from any RAG system."""

    text: str
    citations: tuple[str, ...] = ()
    confidence: float = 0.0
    abstained: bool = False
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    provider: str = ""


@runtime_checkable
class RAGSystemAdapter(Protocol):
    """Uniform boundary used by the experiment runner."""

    kind: str

    def configure(self, config: ExperimentConfig) -> None: ...

    def retrieve(
        self, query: str, top_k: int, filters: dict[str, str] | None = None
    ) -> list[RetrievedItem]: ...

    def generate(self, query: str, evidence: Sequence[RetrievedItem]) -> GeneratedOutput: ...

    def health(self) -> HealthStatus: ...
