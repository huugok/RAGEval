"""Adapter for the in-process RAGEval pipeline (reference system)."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from rageval.config import Settings
from rageval.domain import Chunk, Evidence, QueryFilters, SearchHit
from rageval.generation import RAGPipeline
from rageval.platform.adapters.base import GeneratedOutput, RetrievedItem
from rageval.platform.models import ExperimentConfig, HealthStatus, SystemSpec, digest


class LocalSystemAdapter:
    """Wraps RAGPipeline so it can be evaluated like any external system."""

    kind = "local"

    def __init__(self, spec: SystemSpec) -> None:
        self.spec = spec
        self.config = spec.config
        self._pipeline: RAGPipeline | None = None
        self._evidence: dict[str, Evidence] = {}
        self._experiment: ExperimentConfig | None = None
        self.index_name = f"ival-{self.spec.id}"

    def _settings(self) -> Settings:
        config = self.config
        models = self._experiment.models if self._experiment else ExperimentConfig(
            system_id=self.spec.id, dataset_id="none"
        ).models
        embedding_provider = models.embedding.provider
        if embedding_provider not in {"hashing", "sentence-transformers"} and not (
            embedding_provider == "openai-compatible" and models.embedding.base_url
        ):
            embedding_provider = "hashing"
        llm_provider = models.llm.provider
        if llm_provider != "extractive" and not (
            llm_provider == "openai-compatible" and models.llm.base_url
        ):
            llm_provider = "extractive"
        dimension = int(config.get("embedding_dim", 384))
        embed_fingerprint = digest(
            f"{embedding_provider}|{models.embedding.model}|{dimension}"
        )[:10]
        self.index_name = f"ival-{self.spec.id}-{embed_fingerprint}"
        return Settings(
            storage_backend=str(config.get("storage_backend", "memory")),
            index_dir=str(config.get("index_dir", "./data/index")),
            index_name=self.index_name,
            embedding_dim=dimension,
            embedding_provider=embedding_provider,
            embedding_model=models.embedding.model,
            llm_provider=llm_provider,
            reranker_model=models.reranker.model,
            reranker_base_url=models.reranker.base_url,
            reranker_api_key=(
                os.environ.get(models.reranker.api_key_env, "")
                if models.reranker.api_key_env
                else ""
            ),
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
        selected: list[Evidence] = []
        for index, item in enumerate(evidence):
            cached = self._evidence.get(item.chunk_id)
            if cached is None:
                # fixed_retrieval and gold_context hand over evidence produced
                # by another system or by the dataset itself.
                chunk = Chunk(
                    id=item.chunk_id,
                    document_id=item.document_id,
                    text=item.text,
                    ordinal=index,
                    metadata=dict(item.metadata),
                )
                cached = Evidence(
                    hit=SearchHit(chunk=chunk, score=item.score),
                    rerank_score=item.score,
                    excerpt=item.text,
                )
            selected.append(cached)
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
            stats["index_name"] = self.index_name
            return HealthStatus(
                healthy=True,
                details={key: str(value) for key, value in stats.items()},
            )
        except Exception as exc:
            return HealthStatus(healthy=False, details={"error": str(exc)})
