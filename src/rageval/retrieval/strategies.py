"""Retrieval strategies: lexical BM25, semantic vectors and hybrid RRF."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from rageval.domain import Chunk, QueryFilters, SearchHit
from rageval.indexing import EmbeddingProvider, LexicalIndex, VectorIndex


@runtime_checkable
class RetrievalStrategy(Protocol):
    name: str

    def search(
        self, query: str, top_k: int, filters: QueryFilters | None = None
    ) -> list[SearchHit]: ...


def to_hits(
    results: list[tuple[str, float]],
    chunks: Mapping[str, Chunk],
    strategy: str,
) -> list[SearchHit]:
    hits: list[SearchHit] = []
    for rank, (chunk_id, score) in enumerate(results, start=1):
        chunk = chunks.get(chunk_id)
        if chunk is None:
            continue
        hits.append(
            SearchHit(
                chunk=chunk,
                score=score,
                scores_by_strategy={strategy: score},
                rank=rank,
            )
        )
    return hits


class LexicalRetrieval:
    name = "lexical"

    def __init__(self, index: LexicalIndex) -> None:
        self.index = index

    def search(
        self, query: str, top_k: int, filters: QueryFilters | None = None
    ) -> list[SearchHit]:
        return to_hits(self.index.search(query, top_k, filters), self.index.chunks, "bm25")


class SemanticRetrieval:
    name = "semantic"

    def __init__(self, index: VectorIndex, provider: EmbeddingProvider) -> None:
        self.index = index
        self.provider = provider

    def search(
        self, query: str, top_k: int, filters: QueryFilters | None = None
    ) -> list[SearchHit]:
        vector = self.provider.embed([query])[0]
        return to_hits(self.index.search(vector, top_k, filters), self.index.chunks, self.name)


class HybridRetrieval:
    """Rank fusion of lexical and semantic results using RRF."""

    name = "hybrid"

    def __init__(
        self,
        lexical: LexicalRetrieval,
        semantic: SemanticRetrieval,
        *,
        alpha: float = 0.5,
        rrf_k: int = 60,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        self.lexical = lexical
        self.semantic = semantic
        self.alpha = alpha
        self.rrf_k = rrf_k

    def search(
        self, query: str, top_k: int, filters: QueryFilters | None = None
    ) -> list[SearchHit]:
        lexical_hits = self.lexical.search(query, top_k, filters)
        semantic_hits = self.semantic.search(query, top_k, filters)
        fused: dict[str, SearchHit] = {}
        for hits, weight, strategy in (
            (lexical_hits, 1.0 - self.alpha, "bm25"),
            (semantic_hits, self.alpha, "semantic"),
        ):
            for hit in hits:
                contribution = weight / (self.rrf_k + hit.rank)
                key = hit.chunk.id
                if key in fused:
                    existing = fused[key]
                    existing.score += contribution
                    existing.scores_by_strategy[strategy] = hit.score
                else:
                    fused[key] = SearchHit(
                        chunk=hit.chunk,
                        score=contribution,
                        scores_by_strategy={strategy: hit.score},
                    )
        ordered = sorted(fused.values(), key=lambda hit: (-hit.score, hit.chunk.id))[:top_k]
        for rank, hit in enumerate(ordered, start=1):
            hit.rank = rank
        return ordered
