"""Reproducible evaluation runner."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from rageval.config import RetrievalMode, Settings
from rageval.domain import QueryFilters
from rageval.evaluation.datasets import GoldenCase, GoldenDataset
from rageval.evaluation.metrics import (
    answer_faithfulness,
    answer_relevance,
    citation_correctness,
    mean,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rageval.generation import RAGPipeline
from rageval.logging import get_logger

logger = get_logger(__name__)


class CaseResult(BaseModel):
    case_id: str
    query: str
    answerable: bool
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    recall_at_k: float = 0.0
    precision_at_k: float = 0.0
    mrr: float = 0.0
    ndcg_at_k: float = 0.0
    faithfulness: float = 0.0
    answer_relevance: float = 0.0
    citation_correctness: float = 0.0
    abstained: bool = False
    abstention_correct: bool = False
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    answer_text: str = ""
    answer_citations: list[str] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    dataset: str
    dataset_version: str
    generated_at: str
    config: dict[str, object]
    k: int
    retrieval_mode: RetrievalMode
    aggregates: dict[str, float]
    cases: list[CaseResult]


class EvaluationRunner:
    """Runs a golden dataset against a pipeline and produces a JSON report."""

    def __init__(self, settings: Settings, *, top_k: int | None = None) -> None:
        self.settings = settings
        self.top_k = top_k or settings.top_k

    @staticmethod
    def relevant_chunks(case: GoldenCase, pipeline: RAGPipeline) -> set[str]:
        result: set[str] = set()
        for chunk in pipeline.store.chunks.values():
            document = pipeline.store.documents.get(chunk.document_id)
            source = document.source_uri if document else ""
            if case.relevant_sources and not any(
                source.endswith(path) for path in case.relevant_sources
            ):
                continue
            lowered = chunk.text.casefold()
            if case.relevant_keywords and not any(
                keyword.casefold() in lowered for keyword in case.relevant_keywords
            ):
                continue
            result.add(chunk.id)
        return result

    def evaluate(
        self,
        dataset: GoldenDataset,
        corpus_dir: str | Path,
        *,
        mode: RetrievalMode | None = None,
    ) -> EvaluationReport:
        pipeline = RAGPipeline(self.settings)
        report, _ = asyncio.run(pipeline.ingest(corpus_dir))
        if report.errors:
            logger.warning("evaluation ingestion had errors", errors=report.errors)
        results: list[CaseResult] = []

        for case in dataset.cases:
            relevant = self.relevant_chunks(case, pipeline)
            filters = QueryFilters(**case.metadata_filters) if case.metadata_filters else None
            answer, hits, _ = pipeline.answer_with_details(
                case.query, filters=filters, top_k=self.top_k, mode=mode
            )
            retrieved = [hit.chunk.id for hit in hits]
            results.append(
                CaseResult(
                    case_id=case.id,
                    query=case.query,
                    answerable=case.answerable,
                    retrieved_chunk_ids=retrieved,
                    relevant_chunk_ids=sorted(relevant),
                    recall_at_k=recall_at_k(retrieved, relevant, self.top_k),
                    precision_at_k=precision_at_k(retrieved, relevant, self.top_k),
                    mrr=reciprocal_rank(retrieved, relevant),
                    ndcg_at_k=ndcg_at_k(retrieved, relevant, self.top_k),
                    faithfulness=answer_faithfulness(answer),
                    answer_relevance=answer_relevance(answer, case.expected_facts),
                    citation_correctness=citation_correctness(answer, relevant),
                    abstained=answer.abstained,
                    abstention_correct=(
                        answer.abstained if not case.answerable else not answer.abstained
                    ),
                    latency_ms=answer.latency_ms,
                    cost_usd=answer.cost_usd,
                    answer_text=answer.text,
                    answer_citations=[citation.chunk_id for citation in answer.citations],
                )
            )

        latencies = [item.latency_ms for item in results]
        answerable = [item for item in results if item.answerable]
        aggregates = {
            "recall_at_k": mean([item.recall_at_k for item in results]),
            "precision_at_k": mean([item.precision_at_k for item in results]),
            "mrr": mean([item.mrr for item in results]),
            "ndcg_at_k": mean([item.ndcg_at_k for item in results]),
            "faithfulness": mean([item.faithfulness for item in results]),
            "answer_relevance": mean([item.answer_relevance for item in results]),
            "citation_correctness": mean([item.citation_correctness for item in results]),
            "abstention_accuracy": mean([float(item.abstention_correct) for item in results]),
            "answerable_recall_at_k": mean([item.recall_at_k for item in answerable]),
            "answerable_precision_at_k": mean([item.precision_at_k for item in answerable]),
            "answerable_ndcg_at_k": mean([item.ndcg_at_k for item in answerable]),
            "latency_mean_ms": mean(latencies),
            "latency_p95_ms": percentile(latencies, 0.95),
            "cost_per_query_usd": mean([item.cost_usd for item in results]),
            "cost_total_usd": sum(item.cost_usd for item in results),
        }
        return EvaluationReport(
            dataset=dataset.name,
            dataset_version=dataset.version,
            generated_at=datetime.now(UTC).isoformat(),
            config=self.settings.public_dict(),
            k=self.top_k,
            retrieval_mode=mode or self.settings.retrieval_mode,
            aggregates=aggregates,
            cases=results,
        )

    @staticmethod
    def save(report: EvaluationReport, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(report.model_dump_json(indent=2), encoding="utf-8")
