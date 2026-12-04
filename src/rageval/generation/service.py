"""End-to-end RAG pipeline composition."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from rageval.config import RetrievalMode, Settings
from rageval.domain import Answer, Evidence, QueryFilters, SearchHit
from rageval.generation.grounded import GroundedGenerator
from rageval.generation.providers import make_llm_provider
from rageval.indexing import (
    BaseIndexStore,
    EmbeddingProvider,
    Indexer,
    IndexingStats,
    make_embedding_provider,
    make_store,
)
from rageval.ingestion import IngestionPipeline, IngestionReport, LocalDirectoryConnector
from rageval.logging import get_logger, get_request_id
from rageval.reranking import RerankingService
from rageval.retrieval import RetrievalService

logger = get_logger(__name__)


class RAGPipeline:
    """Wires ingestion, indexing, retrieval, reranking and generation."""

    def __init__(
        self,
        settings: Settings,
        store: BaseIndexStore | None = None,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self.settings = settings
        self.embedding_provider = embedding_provider or make_embedding_provider(
            settings.embedding_provider,
            dimension=settings.embedding_dim,
            model=settings.embedding_model,
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key,
            model_name=settings.embedding_model_name,
        )
        self.store = store or self._make_store()
        self.indexer = Indexer(self.store, self.embedding_provider, settings.embedding_batch_size)
        self.retrieval = RetrievalService(self.store, self.embedding_provider, settings)
        self.reranking = RerankingService(settings)
        self.generator = GroundedGenerator(
            self.store.documents,
            make_llm_provider(
                settings.llm_provider,
                base_url=settings.llm_base_url,
                model=settings.llm_model,
                api_key=settings.llm_api_key,
                temperature=settings.llm_temperature,
                documents=self.store.documents,
                max_context_chars=settings.max_context_chars,
                prompt_template=settings.llm_prompt_template,
                retries=settings.llm_retries,
                input_price_per_1k=settings.llm_input_price_per_1k,
                output_price_per_1k=settings.llm_output_price_per_1k,
            ),
            settings,
        )

    def _make_store(self) -> BaseIndexStore:
        store = make_store(
            self.settings.storage_backend,
            self.embedding_provider,
            path=self.settings.index_path,
            database_url=self.settings.database_url,
        )
        if not isinstance(store, BaseIndexStore):
            raise TypeError(f"unsupported store implementation: {type(store).__name__}")
        return store

    def sync_index(self) -> IndexingStats:
        return self.indexer.sync()

    def save(self) -> None:
        self.indexer.save()

    async def ingest(
        self, source_dir: str | Path, *, prune: bool = False, save: bool = True
    ) -> tuple[IngestionReport, IndexingStats]:
        """Ingest a directory, index only changed chunks and persist the snapshot."""
        connector = LocalDirectoryConnector(source_dir)
        report = await IngestionPipeline(self.store, self.settings).ingest(connector, prune=prune)
        stats = await self.indexer.async_sync()
        if save:
            self.save()
        return report, stats

    def answer_with_details(
        self,
        query: str,
        *,
        filters: QueryFilters | None = None,
        top_k: int | None = None,
        mode: RetrievalMode | None = None,
    ) -> tuple[Answer, list[SearchHit], list[Evidence]]:
        start = time.perf_counter()
        hits = self.retrieval.retrieve(query, top_k=top_k, mode=mode, filters=filters)
        evidence = self.reranking.rerank(query, hits)
        answer = self.generator.generate(query, evidence)
        answer.latency_ms = (time.perf_counter() - start) * 1000
        answer.provider = self.generator.provider.name
        logger.info(
            "answer generated",
            request_id=get_request_id(),
            abstained=answer.abstained,
            citations=len(answer.citations),
            latency_ms=round(answer.latency_ms, 2),
        )
        return answer, hits, evidence

    def answer(
        self,
        query: str,
        *,
        filters: QueryFilters | None = None,
        top_k: int | None = None,
        mode: RetrievalMode | None = None,
    ) -> Answer:
        return self.answer_with_details(query, filters=filters, top_k=top_k, mode=mode)[0]

    async def aanswer(
        self,
        query: str,
        *,
        filters: QueryFilters | None = None,
        top_k: int | None = None,
        mode: RetrievalMode | None = None,
    ) -> Answer:
        return await asyncio.to_thread(
            self.answer, query, filters=filters, top_k=top_k, mode=mode
        )
