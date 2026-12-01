"""Unified retrieval entry point with configurable strategy."""

from __future__ import annotations

from rageval.config import RetrievalMode, Settings
from rageval.domain import QueryFilters, SearchHit
from rageval.indexing import BaseIndexStore, EmbeddingProvider
from rageval.logging import get_logger
from rageval.retrieval.strategies import (
    HybridRetrieval,
    LexicalRetrieval,
    RetrievalStrategy,
    SemanticRetrieval,
)

logger = get_logger(__name__)


class RetrievalService:
    """Builds strategies once and dispatches queries with a shared contract."""

    def __init__(
        self,
        store: BaseIndexStore,
        provider: EmbeddingProvider,
        settings: Settings,
    ) -> None:
        self.store = store
        self.provider = provider
        self.settings = settings
        lexical = LexicalRetrieval(store.lexical)
        semantic = SemanticRetrieval(store.vector, provider)
        self.strategies: dict[RetrievalMode, RetrievalStrategy] = {
            "lexical": lexical,
            "semantic": semantic,
            "hybrid": HybridRetrieval(
                lexical,
                semantic,
                alpha=settings.hybrid_alpha,
                rrf_k=settings.rrf_k,
            ),
        }

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        mode: RetrievalMode | None = None,
        filters: QueryFilters | None = None,
    ) -> list[SearchHit]:
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        limit = top_k if top_k is not None else self.settings.top_k
        if limit < 1:
            raise ValueError("top_k must be >= 1")
        strategy_name = mode or self.settings.retrieval_mode
        hits = self.strategies[strategy_name].search(
            query, max(limit, self.settings.candidate_k), filters
        )
        logger.debug(
            "retrieval completed",
            strategy=strategy_name,
            hits=len(hits),
            query_chars=len(query),
        )
        return hits[:limit]
