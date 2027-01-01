"""Typed contracts shared by every RAG layer."""

from __future__ import annotations

import hashlib
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Document(BaseModel):
    """A normalized source document with a stable identity and version."""

    id: str
    source_uri: str
    title: str
    content: str
    metadata: dict[str, str] = Field(default_factory=dict)
    content_hash: str
    version: int = 1

    @classmethod
    def from_source(
        cls,
        source_uri: str,
        content: str,
        *,
        title: str | None = None,
        metadata: dict[str, str] | None = None,
        version: int = 1,
    ) -> Document:
        normalized_uri = source_uri.replace("\\", "/")
        digest = sha256_text(content)
        return cls(
            id=sha256_text(normalized_uri)[:16],
            source_uri=normalized_uri,
            title=title or normalized_uri.rsplit("/", 1)[-1],
            content=content,
            metadata=dict(metadata or {}),
            content_hash=digest,
            version=version,
        )

    def with_version(self, version: int) -> Document:
        return self.model_copy(update={"version": version})


class Chunk(BaseModel):
    """A retrievable unit of text, linked to its source document."""

    id: str
    document_id: str
    text: str
    ordinal: int
    section_path: tuple[str, ...] = ()
    metadata: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        document_id: str,
        text: str,
        ordinal: int,
        section_path: tuple[str, ...] = (),
        metadata: dict[str, str] | None = None,
    ) -> Chunk:
        identity = f"{document_id}|{ordinal}|{text}"
        return cls(
            id=sha256_text(identity)[:20],
            document_id=document_id,
            text=text,
            ordinal=ordinal,
            section_path=section_path,
            metadata=dict(metadata or {}),
        )

    @field_validator("ordinal")
    @classmethod
    def ordinal_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("ordinal must be non-negative")
        return value


class EmbeddedChunk(BaseModel):
    """A chunk paired with its vector representation."""

    chunk: Chunk
    vector: list[float]

    @field_validator("vector")
    @classmethod
    def vector_non_empty(cls, value: list[float]) -> list[float]:
        if not value:
            raise ValueError("vector must not be empty")
        return value


class QueryFilters(BaseModel):
    """Constraints applied before retrieval, shared by all strategies."""

    document_ids: tuple[str, ...] = ()
    metadata: dict[str, str] = Field(default_factory=dict)
    metadata_contains: dict[str, str] = Field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not (self.document_ids or self.metadata or self.metadata_contains)

    def matches(self, chunk: Chunk, document: Document | None = None) -> bool:
        if self.is_empty:
            return True
        if self.document_ids and chunk.document_id not in self.document_ids:
            return False
        candidates: dict[str, str] = dict(chunk.metadata)
        if document is not None:
            candidates.update(document.metadata)
            candidates["title"] = document.title
            candidates["source_uri"] = document.source_uri
        for key, value in self.metadata.items():
            if candidates.get(key) != value:
                return False
        for key, needle in self.metadata_contains.items():
            if needle.casefold() not in candidates.get(key, "").casefold():
                return False
        return True


class SearchHit(BaseModel):
    """A retrieval result with an auditable score breakdown."""

    chunk: Chunk
    score: float
    scores_by_strategy: dict[str, float] = Field(default_factory=dict)
    rank: int = 0

    @field_validator("rank")
    @classmethod
    def rank_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("rank must be non-negative")
        return value


class Evidence(BaseModel):
    """A reranked candidate selected as support for an answer."""

    hit: SearchHit
    rerank_score: float
    excerpt: str = ""

    @model_validator(mode="after")
    def default_excerpt(self) -> Evidence:
        if not self.excerpt:
            self.excerpt = self.hit.chunk.text
        return self


class Citation(BaseModel):
    """A verifiable pointer from an answer claim to its source."""

    chunk_id: str
    document_id: str
    source_uri: str
    title: str
    section_path: tuple[str, ...] = ()
    quote: str


class Answer(BaseModel):
    """A grounded answer, or an abstention with supporting evidence."""

    query: str
    text: str
    citations: list[Citation] = Field(default_factory=list)
    citation_issues: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    abstained: bool = False
    abstention_reason: (
        Literal["insufficient_evidence", "ambiguous_evidence", "conflicting_evidence", "no_results"]
        | None
    ) = None
    evidence: list[Evidence] = Field(default_factory=list)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    provider: str = ""

    @field_validator("confidence")
    @classmethod
    def confidence_range(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        return value

    @model_validator(mode="after")
    def consistent_state(self) -> Answer:
        if self.abstained and self.abstention_reason is None:
            raise ValueError("abstained answers must state a reason")
        if not self.abstained and not self.citations and not self.citation_issues:
            raise ValueError(
                "non-abstained answers must include citations or record a citation issue"
            )
        return self


class IndexManifest(BaseModel):
    """Metadata guarding against incompatible index/provider combinations."""

    schema_version: int = 1
    embedding_provider: str
    embedding_model: str
    embedding_dim: int
    document_hashes: dict[str, str] = Field(default_factory=dict)
    chunk_count: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)
