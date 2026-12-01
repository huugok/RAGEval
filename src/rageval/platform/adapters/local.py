"""Adapter for the in-process RAGEval pipeline (reference system)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from rageval.config import Settings
from rageval.domain import Evidence, QueryFilters, SearchHit
from rageval.generation import RAGPipeline
from rageval.platform.adapters.base import GeneratedOutput, RetrievedItem
from rageval.platform.models import ExperimentConfig, HealthStatus, SystemSpec


class LocalSystemAdapter:
    """Wraps RAGPipeline so it can be evaluated like any external system."""

    kind = "local"

    def __init__(self, spec: SystemSpec) -> None:
        self.spec = spec
        self.config = spec.config
        self._pipeline: RAGPipeline | None = None
        self._evidence: dict[str, Evidence] = {}
        self._experiment: ExperimentConfig | None = None

    def _settings(self) -> Settings:
        config = self.config
        return Settings(
            storage_backend=str(config.get("storage_backend", "memory")),
            index_dir=str(config.get("index_dir", "./data/index")),
            index_name=f"ival-{self.spec.id}",
            embedding_dim=int(config.get("embedding_dim", 384)),
            llm_provider=str(config.get("llm_provider", "extractive")),
            log_json=False,
        )

    def configure(self, config: ExperimentConfig) -> None:
        self._experiment = config
        settings = self._settings()
        settings = settings.model_copy(
            update={
                "retrieval_mode": config.retrieval_mode,
                "top_k": config.top_k,
                "candidate_k": max(30, config.top_k * 2),
                "hybrid_alpha": config.alpha,
                "reranker_provider": config.reranker,
                "min_rerank_score": config.min_rerank_score,
            }
        )
        pipeline = RAGPipeline(settings)
        source_dir = self.config.get("source_dir")
        if source_dir and not pipeline.store.document_ids():
            # Runs in a worker thread so this works from sync CLI and async API.
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(
                    lambda: asyncio.run(pipeline.ingest(str(source_dir), save=True))
                ).result()
        self._pipeline = pipeline

    @property
    def pipeline(self) -> RAGPipeline:
        if self._pipeline is None:
            self.configure(
                self._experiment
                or ExperimentConfig(system_id=self.spec.id, dataset_id="none")
            )
        assert self._pipeline is not None
        return self._pipeline

    def retrieve(
        self, query: str, top_k: int, filters: dict[str, str] | None = None
    ) -> list[RetrievedItem]:
        hits: list[SearchHit] = self.pipeline.retrieval.retrieve(
            query,
            top_k=top_k,
            mode=self._experiment.retrieval_mode if self._experiment else None,
            filters=QueryFilters(metadata=filters or {}),
        )
        evidence = self.pipeline.reranking.rerank(query, hits)
        self._evidence = {item.hit.chunk.id: item for item in evidence}
        items: list[RetrievedItem] = []
        for item in evidence:
            chunk = item.hit.chunk
            document = self.pipeline.store.documents.get(chunk.document_id)
            items.append(
                RetrievedItem(
                    chunk_id=chunk.id,
                    text=item.excerpt,
                    score=round(item.rerank_score, 6),
                    document_id=chunk.document_id,
                    source_uri=document.source_uri if document else "",
                    metadata=dict(chunk.metadata),
                )
            )
        return items

    def generate(self, query: str, evidence: Sequence[RetrievedItem]) -> GeneratedOutput:
        selected = [
            self._evidence[item.chunk_id]
            for item in evidence
            if item.chunk_id in self._evidence
        ]
        answer = self.pipeline.generator.generate(query, selected)
        return GeneratedOutput(
            text=answer.text,
            citations=tuple(citation.chunk_id for citation in answer.citations),
            confidence=answer.confidence,
            abstained=answer.abstained,
            tokens_in=0,
            tokens_out=0,
            cost_usd=answer.cost_usd,
            provider=answer.provider,
        )

    def health(self) -> HealthStatus:
        try:
            settings = self._settings().model_copy(
                update={
                    "retrieval_mode": (
                        self._experiment.retrieval_mode if self._experiment else "hybrid"
                    ),
                    "reranker_provider": (
                        self._experiment.reranker if self._experiment else "lexical"
                    ),
                }
            )
            stats = RAGPipeline(settings).store.stats()
            return HealthStatus(
                healthy=True,
                details={key: str(value) for key, value in stats.items()},
            )
        except Exception as exc:
            return HealthStatus(healthy=False, details={"error": str(exc)})
