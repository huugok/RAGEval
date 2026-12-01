"""Reranking orchestration with relevance filtering."""

from __future__ import annotations

from collections.abc import Sequence

from rageval.config import Settings
from rageval.domain import Evidence, SearchHit
from rageval.logging import get_logger
from rageval.reranking.base import Reranker
from rageval.reranking.context import ContextSelector
from rageval.reranking.providers import make_reranker

logger = get_logger(__name__)


class RerankingService:
    """Rerank candidates, drop weak evidence and select final context."""

    def __init__(self, settings: Settings, reranker: Reranker | None = None) -> None:
        self.settings = settings
        self.reranker = reranker or make_reranker(
            settings.reranker_provider,
            api_key=settings.reranker_api_key,
            model=settings.reranker_model,
            base_url=settings.reranker_base_url,
        )
        self.selector = ContextSelector(settings.max_context_chars)

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_n: int | None = None,
        min_score: float | None = None,
    ) -> list[Evidence]:
        limit = top_n if top_n is not None else self.settings.reranker_top_n
        threshold = min_score if min_score is not None else self.settings.min_rerank_score
        if limit < 1:
            raise ValueError("top_n must be >= 1")
        ranked = self.reranker.rerank(query, hits, min(limit, len(hits)))
        filtered = [item for item in ranked if item.rerank_score >= threshold]
        logger.debug(
            "reranking completed",
            provider=self.reranker.name,
            candidates=len(hits),
            kept=len(filtered),
        )
        return self.selector.select(filtered)
