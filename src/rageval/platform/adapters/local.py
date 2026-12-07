"""Adapter for the in-process RAGEval pipeline (reference system)."""

from __future__ import annotations

import asyncio
import os
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rageval.config import Settings
from rageval.domain import Chunk, Evidence, QueryFilters, SearchHit
from rageval.generation import RAGPipeline
from rageval.indexing.store import BaseIndexStore
from rageval.platform.adapters.base import GeneratedOutput, RetrievedItem
from rageval.platform.models import (
    ExperimentConfig,
    HealthStatus,
    ModelsConfig,
    SystemSpec,
    digest,
)

_MEMORY_STORE_CACHE: OrderedDict[tuple[Any, ...], BaseIndexStore] = OrderedDict()
_MAX_CACHED_STORES = 8


def _corpus_signature(source_dir: str) -> tuple[tuple[str, int, int], ...]:
    root = Path(source_dir).expanduser().resolve()
    if root.is_file():
        stat = root.stat()
        return ((root.name, stat.st_mtime_ns, stat.st_size),)
    if not root.is_dir():
        return ()
    entries: list[tuple[str, int, int]] = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            stat = path.stat()
            entries.append((str(path.relative_to(root)), stat.st_mtime_ns, stat.st_size))
    return tuple(entries)


class LocalSystemAdapter:
    """Wraps RAGPipeline so it can be evaluated like any external system."""

    kind = "local"

    def __init__(self, spec: SystemSpec) -> None:
        self.spec = spec
        self.config = spec.config
        self._pipeline: RAGPipeline | None = None
        self._evidence: dict[str, Evidence] = {}
        self._last_candidates: list[RetrievedItem] = []
        self._experiment: ExperimentConfig | None = None
        self.index_name = f"ival-{self.spec.id}"

    def _reranker_provider(self, models: ModelsConfig) -> str:
        configured = (
            self._experiment.reranker if self._experiment is not None else "lexical"
        )
        spec_provider = models.reranker.provider
        if spec_provider != "lexical":
            if configured not in {"lexical", spec_provider}:
                raise ValueError(
                    "experiment.reranker and models.reranker.provider disagree"
                )
            return spec_provider
        return configured

    def _settings(self) -> Settings:
        config = self.config
        models = self._experiment.models if self._experiment else ExperimentConfig(
            system_id=self.spec.id, dataset_id="none"
        ).models
        embedding_provider = models.embedding.provider
        if embedding_provider not in {"hashing", "sentence-transformers", "openai-compatible"}:
            raise ValueError(f"unsupported local embedding provider: {embedding_provider}")
        if embedding_provider == "openai-compatible" and not models.embedding.base_url:
            raise ValueError("openai-compatible embeddings require models.embedding.base_url")
        llm_provider = models.llm.provider
        if llm_provider not in {"extractive", "openai-compatible"}:
            raise ValueError(f"unsupported local LLM provider: {llm_provider}")
        if llm_provider == "openai-compatible" and not models.llm.base_url:
            raise ValueError("openai-compatible LLM requires models.llm.base_url")
        default_dim = config.get("embedding_dim", 384 if embedding_provider == "hashing" else 0)
        dimension = int(
            models.embedding.parameters.get(
                "dimensions", models.embedding.parameters.get("dimension", default_dim)
            )
        )
        raw_temp = models.llm.parameters.get("temperature", 0.0)
        llm_temperature = float(raw_temp) if raw_temp is not None else None
        embed_fingerprint = digest(
            f"{models.embedding.fingerprint}|{dimension}"
        )[:10]
        embedding_api_key = (
            os.environ.get(models.embedding.api_key_env, "")
            if models.embedding.api_key_env
            else ""
        )
        llm_api_key = (
            os.environ.get(models.llm.api_key_env, "") if models.llm.api_key_env else ""
        )
        if models.embedding.api_key_env and not embedding_api_key:
            raise ValueError(f"environment variable {models.embedding.api_key_env} is not set")
        if models.llm.api_key_env and not llm_api_key:
            raise ValueError(f"environment variable {models.llm.api_key_env} is not set")
        reranker_provider = self._reranker_provider(models)
        reranker_model = models.reranker.model
        if (
            reranker_provider != models.reranker.provider
            and reranker_model == "lexical-v1"
        ):
            reranker_model = ""
        reranker_api_key = (
            os.environ.get(models.reranker.api_key_env, "")
            if models.reranker.api_key_env
            else os.environ.get("RAG_RERANKER_API_KEY", "")
        )
        if models.reranker.api_key_env and not reranker_api_key:
            raise ValueError(f"environment variable {models.reranker.api_key_env} is not set")
        self.index_name = f"ival-{self.spec.id}-{embed_fingerprint}"
        return Settings(
            storage_backend=str(config.get("storage_backend", "memory")),
            index_dir=str(config.get("index_dir", "./data/index")),
            index_name=self.index_name,
            embedding_dim=dimension,
            embedding_provider=embedding_provider,
            embedding_model=models.embedding.model,
            embedding_base_url=models.embedding.base_url,
            embedding_api_key=embedding_api_key,
            llm_provider=llm_provider,
            llm_base_url=models.llm.base_url,
            llm_api_key=llm_api_key,
            llm_model=models.llm.model if llm_provider != "extractive" else "",
            llm_temperature=llm_temperature,
            llm_max_tokens=models.llm.max_tokens,
            llm_retries=models.llm.retries,
            llm_parameters={
                key: value
                for key, value in models.llm.parameters.items()
                if key != "temperature"
            },
            llm_prompt_template=models.llm.prompt_template,
            llm_input_price_per_1k=models.llm.input_price_per_1k,
            llm_output_price_per_1k=models.llm.output_price_per_1k,
            reranker_model=reranker_model,
            reranker_base_url=models.reranker.base_url,
            reranker_api_key=reranker_api_key,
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
                "reranker_provider": self._reranker_provider(config.models),
                "min_rerank_score": config.min_rerank_score,
            }
        )
        source_dir = self.config.get("source_dir")
        if source_dir and settings.storage_backend == "memory":
            resolved_dir = str(Path(str(source_dir)).expanduser().resolve())
            cache_key = (
                resolved_dir,
                settings.embedding_provider,
                settings.embedding_model,
                settings.embedding_base_url,
                settings.embedding_dim,
                settings.chunk_size,
                settings.chunk_overlap,
                _corpus_signature(resolved_dir),
            )
            cached = _MEMORY_STORE_CACHE.get(cache_key)
            if cached is not None:
                _MEMORY_STORE_CACHE.move_to_end(cache_key)
                self._pipeline = RAGPipeline(settings, store=cached)
                return
            pipeline = RAGPipeline(settings)
            # Runs in a worker thread so this works from sync CLI and async API.
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(
                    lambda: asyncio.run(pipeline.ingest(str(source_dir), save=True))
                ).result()
            _MEMORY_STORE_CACHE[cache_key] = pipeline.store
            if len(_MEMORY_STORE_CACHE) > _MAX_CACHED_STORES:
                _MEMORY_STORE_CACHE.popitem(last=False)
            self._pipeline = pipeline
            return

        pipeline = RAGPipeline(settings)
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
        self._last_candidates = [
            RetrievedItem(
                chunk_id=hit.chunk.id,
                text=hit.chunk.text,
                score=round(hit.score, 6),
                document_id=hit.chunk.document_id,
                source_uri=(
                    self.pipeline.store.documents[hit.chunk.document_id].source_uri
                    if hit.chunk.document_id in self.pipeline.store.documents
                    else ""
                ),
                metadata=dict(hit.chunk.metadata),
            )
            for hit in hits
        ]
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

    def last_candidates(self) -> list[RetrievedItem]:
        """Return the pre-rerank candidate pool from the most recent retrieve()."""
        return list(self._last_candidates)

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
            tokens_in=answer.tokens_in,
            tokens_out=answer.tokens_out,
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
                        self._reranker_provider(self._experiment.models)
                        if self._experiment
                        else "lexical"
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
