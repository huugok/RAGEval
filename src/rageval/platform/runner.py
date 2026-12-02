"""Experiment execution against any registered RAG system."""

from __future__ import annotations

import time
from typing import Any

from rageval.domain import Answer, Citation
from rageval.evaluation.datasets import GoldenCase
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
from rageval.evaluation.relevance import resolve_by_spans, span_text
from rageval.logging import get_logger
from rageval.platform.adapters import RetrievedItem, make_adapter
from rageval.platform.errors import ExperimentError
from rageval.platform.identity import code_revision
from rageval.platform.models import (
    CaseResult,
    ExperimentConfig,
    ExperimentResult,
    utc_now,
)
from rageval.platform.registry import DatasetRegistry, SystemRegistry

logger = get_logger(__name__)


def resolve_legacy_relevant(
    case: GoldenCase, items: list[RetrievedItem]
) -> tuple[set[str], list[str]]:
    """v1 relevance signals, kept for cases without usable gold spans."""
    if case.relevant_chunk_ids:
        return set(case.relevant_chunk_ids), list(case.relevant_chunk_ids)

    relevant: set[str] = set()
    for item in items:
        if case.relevant_document_ids and item.document_id in case.relevant_document_ids:
            relevant.add(item.chunk_id)
            continue
        if case.relevant_sources and not any(
            item.source_uri.endswith(path) for path in case.relevant_sources
        ):
            continue
        lowered = item.text.casefold()
        if case.relevant_keywords and any(
            keyword.casefold() in lowered for keyword in case.relevant_keywords
        ):
            relevant.add(item.chunk_id)
    return relevant, sorted(relevant)


def resolve_relevant(
    case: GoldenCase,
    items: list[RetrievedItem],
    top_k: int,
    *,
    corpus_source: str = "",
    gold_span_overlap: float = 0.6,
) -> tuple[set[str], list[str], str]:
    """Resolve relevance from gold text spans, with a v1 fallback.

    The returned method is recorded in the trace so an agent can tell whether
    the score came from gold spans or from legacy annotations.
    """
    del top_k
    resolved = [
        (span, text)
        for span in case.gold_spans
        if (text := span_text(span, corpus_source)).strip()
    ]
    if resolved:
        ids = resolve_by_spans(resolved, items, gold_span_overlap)
        return set(ids), ids, "gold_spans"
    relevant, ids = resolve_legacy_relevant(case, items)
    method = "legacy_v1" if not case.gold_spans else "legacy_fallback"
    return relevant, ids, method


def build_answer(
    case: GoldenCase,
    text: str,
    citations: tuple[str, ...],
    abstained: bool,
    confidence: float,
    items: list[RetrievedItem],
) -> Answer:
    """Reconstruct a domain Answer so shared quality metrics can be reused."""
    if abstained:
        return Answer(
            query=case.query,
            text=text,
            abstained=True,
            abstention_reason="insufficient_evidence",
            confidence=confidence,
        )
    by_id = {item.chunk_id: item for item in items}
    mapped = [
        Citation(
            chunk_id=chunk_id,
            document_id=by_id[chunk_id].document_id,
            source_uri=by_id[chunk_id].source_uri,
            title=by_id[chunk_id].source_uri.rsplit("/", 1)[-1],
            quote=by_id[chunk_id].text[:300],
        )
        for chunk_id in citations
        if chunk_id in by_id
    ]
    if not mapped:
        first = items[0] if items else None
        if first:
            mapped = [
                Citation(
                    chunk_id=first.chunk_id,
                    document_id=first.document_id,
                    source_uri=first.source_uri,
                    title=first.source_uri.rsplit("/", 1)[-1],
                    quote=first.text[:300],
                )
            ]
    if not mapped:
        return Answer(
            query=case.query,
            text=text,
            abstained=True,
            abstention_reason="no_results",
            confidence=confidence,
        )
    return Answer(
        query=case.query,
        text=text,
        citations=mapped,
        confidence=confidence,
    )


class ExperimentRunner:
    """Runs a dataset through a system adapter and records a full trace."""

    def __init__(
        self,
        systems: SystemRegistry,
        datasets: DatasetRegistry,
    ) -> None:
        self.systems = systems
        self.datasets = datasets

    def run(self, config: ExperimentConfig) -> tuple[ExperimentResult, list[dict[str, Any]]]:
        try:
            system = self.systems.get(config.system_id)
            dataset = self.datasets.get(config.dataset_id)
        except Exception as exc:
            raise ExperimentError(str(exc), "register the system and dataset first") from exc

        config = config.model_copy(
            update={
                "dataset_version": dataset.version,
                "system_version": system.version,
                "dataset_checksum": dataset.checksum,
                "git_sha": config.git_sha or code_revision(),
            }
        )
        cases = self.datasets.load_cases(config.dataset_id).cases
        adapter = make_adapter(system)
        adapter.configure(config)
        started = time.perf_counter()
        results: list[CaseResult] = []
        trace: list[dict[str, Any]] = []
        errors: list[str] = []

        for case in cases:
            filters = {**case.metadata_filters, **config.filters}
            for repetition in range(config.repetitions):
                trace.append(
                    {
                        "case_id": case.id,
                        "event": "case_start",
                        "repetition": repetition,
                        "timestamp": utc_now(),
                    }
                )
                try:
                    retrieve_started = time.perf_counter()
                    items = adapter.retrieve(case.query, config.top_k, filters)
                    retrieve_ms = (time.perf_counter() - retrieve_started) * 1000
                    trace.append(
                        {
                            "case_id": case.id,
                            "event": "retrieve",
                            "repetition": repetition,
                            "duration_ms": round(retrieve_ms, 3),
                            "top_k": config.top_k,
                            "result_count": len(items),
                            "result_ids": [item.chunk_id for item in items],
                            "timestamp": utc_now(),
                        }
                    )
                    (
                        relevant,
                        relevant_ids,
                        relevance_method,
                    ) = resolve_relevant(
                        case,
                        items,
                        config.top_k,
                        corpus_source=dataset.corpus_source,
                        gold_span_overlap=config.gold_span_overlap,
                    )
                    trace.append(
                        {
                            "case_id": case.id,
                            "event": "relevance",
                            "repetition": repetition,
                            "method": relevance_method,
                            "spans": len(case.gold_spans),
                            "threshold": config.gold_span_overlap,
                            "relevant_ids": relevant_ids,
                            "timestamp": utc_now(),
                        }
                    )
                    retrieved = [item.chunk_id for item in items]

                    generate_started = time.perf_counter()
                    output = adapter.generate(case.query, items)
                    generate_ms = (time.perf_counter() - generate_started) * 1000
                    trace.append(
                        {
                            "case_id": case.id,
                            "event": "generate",
                            "repetition": repetition,
                            "duration_ms": round(generate_ms, 3),
                            "abstained": output.abstained,
                            "citations": list(output.citations),
                            "provider": output.provider,
                            "timestamp": utc_now(),
                        }
                    )

                    answer = build_answer(
                        case, output.text, output.citations, output.abstained,
                        output.confidence, items,
                    )
                    facts = tuple(case.expected_facts) + tuple(case.expected_answer_contains)
                    results.append(
                        CaseResult(
                            case_id=case.id,
                            query=case.query,
                            intent=case.intent,
                            answerable=case.answerable,
                            retrieved_ids=retrieved,
                            relevant_ids=relevant_ids,
                            relevance_method=relevance_method,
                            recall_at_k=recall_at_k(retrieved, relevant, config.top_k),
                            precision_at_k=precision_at_k(retrieved, relevant, config.top_k),
                            mrr=reciprocal_rank(retrieved, relevant),
                            ndcg_at_k=ndcg_at_k(retrieved, relevant, config.top_k),
                            faithfulness=answer_faithfulness(answer),
                            answer_relevance=answer_relevance(answer, facts),
                            citation_correctness=citation_correctness(answer, relevant),
                            abstained=output.abstained,
                            abstention_correct=(
                                output.abstained if not case.answerable else not output.abstained
                            ),
                            latency_ms=retrieve_ms + generate_ms,
                            cost_usd=output.cost_usd,
                            answer_text=output.text,
                            citations=list(output.citations),
                        )
                    )
                except Exception as exc:  # isolate failures per case
                    message = f"{case.id}: {type(exc).__name__}: {exc}"
                    errors.append(message)
                    trace.append(
                        {
                            "case_id": case.id,
                            "event": "error",
                            "error": message,
                            "timestamp": utc_now(),
                        }
                    )
                    logger.warning("experiment case failed", case_id=case.id, error=message[:200])

        duration = (time.perf_counter() - started) * 1000
        answerable = [item for item in results if item.answerable]
        latencies = [item.latency_ms for item in results]
        metrics = {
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
        status = "completed" if not errors else ("failed" if not results else "partial")
        result = ExperimentResult(
            experiment_id=config.experiment_id,
            config=config,
            status=status,
            duration_ms=round(duration, 3),
            metrics=metrics,
            cases=results,
            errors=errors,
        )
        logger.info(
            "experiment completed",
            experiment_id=result.experiment_id,
            status=status,
            cases=len(results),
        )
        return result, trace
