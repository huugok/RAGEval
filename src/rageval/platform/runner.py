"""Experiment execution against any registered RAG system."""

from __future__ import annotations

import json
import time
from typing import Any

from rageval.domain import Answer, Citation
from rageval.evaluation.datasets import GoldenCase
from rageval.evaluation.metrics import (
    answer_faithfulness,
    answer_relevance,
    behavior_accuracy,
    citation_correctness,
    citation_format_rate,
    detect_behavior,
    detect_language,
    forbidden_claims_rate,
    mean,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    required_facts_recall,
)
from rageval.evaluation.relevance import resolve_by_spans, span_text
from rageval.logging import get_logger
from rageval.platform.adapters import RetrievedItem, make_adapter
from rageval.platform.errors import ExperimentError
from rageval.platform.evidence import EvidenceCache
from rageval.platform.identity import code_revision
from rageval.platform.models import (
    CaseResult,
    ExperimentConfig,
    ExperimentResult,
    digest,
    utc_now,
)
from rageval.platform.registry import DatasetRegistry, SystemRegistry

logger = get_logger(__name__)


def evidence_fingerprint(items: list[RetrievedItem]) -> str:
    """Hash of the evidence a candidate actually received."""
    return digest(
        json.dumps([[item.chunk_id, item.text] for item in items], ensure_ascii=False)
    )


def gold_evidence(case: GoldenCase, corpus_source: str) -> list[RetrievedItem]:
    """Build generation evidence from the gold excerpts of a case."""
    items: list[RetrievedItem] = []
    for index, span in enumerate(case.gold_spans):
        text = span_text(span, corpus_source)
        if text.strip():
            items.append(
                RetrievedItem(
                    chunk_id=f"gold-{index}",
                    text=text,
                    score=1.0,
                    document_id=span.document_id,
                    source_uri=f"gold://{span.document_id}",
                )
            )
    return items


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
            quote=by_id[chunk_id].text,
        )
        for chunk_id in citations
        if chunk_id in by_id
    ]
    if not mapped:
        # Invalid citation formatting is measured as a defect, never hidden by
        # inventing a citation or by turning the answer into an abstention.
        return Answer(
            query=case.query,
            text=text,
            citation_issues=["invalid_citation_format" if citations else "missing_citation"],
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
        if config.comparison_mode == "gold_context":
            missing = [
                case.id
                for case in cases
                if not gold_evidence(case, dataset.corpus_source)
            ]
            if missing:
                raise ExperimentError(
                    f"gold_context needs gold text for cases: {', '.join(missing[:5])}",
                    "add gold_spans.text or register the dataset with its corpus",
                )
        if config.comparison_mode == "fixed_retrieval" and not config.retrieval_system_id:
            raise ExperimentError(
                "fixed_retrieval requires an explicit retrieval_system_id",
                "register one reference retrieval system and pass --retrieval-system",
            )
        adapter = make_adapter(system)
        adapter.configure(config)
        retrieval_adapter = adapter
        retrieval_version = ""
        if config.retrieval_system_id:
            try:
                retrieval_spec = (
                    system
                    if config.retrieval_system_id == config.system_id
                    else self.systems.get(config.retrieval_system_id)
                )
            except Exception as exc:
                raise ExperimentError(str(exc), "register the retrieval system first") from exc
            if config.retrieval_system_id != config.system_id:
                retrieval_adapter = make_adapter(retrieval_spec)
                retrieval_adapter.configure(config)
            retrieval_version = digest(
                json.dumps(
                    {
                        "id": retrieval_spec.id,
                        "version": retrieval_spec.version,
                        "config": retrieval_spec.config,
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                    default=str,
                )
            )
        cache = EvidenceCache(self.datasets.path.parent)
        started = time.perf_counter()
        results: list[CaseResult] = []
        trace: list[dict[str, Any]] = []
        errors: list[str] = []
        retrieve_times: list[float] = []
        generate_times: list[float] = []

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
                    retrieve_ms = 0.0
                    evidence_source = "gold"
                    if config.comparison_mode == "gold_context":
                        items = gold_evidence(case, dataset.corpus_source)
                    elif config.comparison_mode == "fixed_retrieval":
                        cache_key = EvidenceCache.key(
                            config, case.id, retrieval_version
                        )
                        retrieve_started = time.perf_counter()
                        with cache.lock(cache_key):
                            cached = cache.get(cache_key)
                            if cached is not None:
                                items = cached
                                evidence_source = "cache"
                            else:
                                items = retrieval_adapter.retrieve(
                                    case.query, config.top_k, filters
                                )
                                cache.put(cache_key, items)
                                evidence_source = "retrieved"
                        retrieve_ms = (time.perf_counter() - retrieve_started) * 1000
                    else:
                        retrieve_started = time.perf_counter()
                        items = retrieval_adapter.retrieve(case.query, config.top_k, filters)
                        retrieve_ms = (time.perf_counter() - retrieve_started) * 1000
                        evidence_source = "system"
                    if retrieve_ms:
                        retrieve_times.append(retrieve_ms)
                    trace.append(
                        {
                            "case_id": case.id,
                            "event": "retrieve",
                            "repetition": repetition,
                            "source": evidence_source,
                            "duration_ms": round(retrieve_ms, 3),
                            "top_k": config.top_k,
                            "result_count": len(items),
                            "result_ids": [item.chunk_id for item in items],
                            "evidence_fingerprint": evidence_fingerprint(items),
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
                    post_recall = recall_at_k(retrieved, relevant, config.top_k)
                    post_ndcg = ndcg_at_k(retrieved, relevant, config.top_k)
                    pre_recall: float | None = None
                    pre_ndcg: float | None = None
                    rerank_gain: float | None = None
                    if (
                        config.comparison_mode == "end_to_end"
                        and hasattr(retrieval_adapter, "last_candidates")
                    ):
                        pre_items = retrieval_adapter.last_candidates()
                        if pre_items:
                            pre_relevant, _, _ = resolve_relevant(
                                case,
                                pre_items,
                                config.top_k,
                                corpus_source=dataset.corpus_source,
                                gold_span_overlap=config.gold_span_overlap,
                            )
                            pre_ids = [item.chunk_id for item in pre_items]
                            pre_recall = recall_at_k(pre_ids, pre_relevant, config.top_k)
                            pre_ndcg = ndcg_at_k(pre_ids, pre_relevant, config.top_k)
                            rerank_gain = round(post_ndcg - pre_ndcg, 6)

                    generate_started = time.perf_counter()
                    output = adapter.generate(case.query, items)
                    generate_ms = (time.perf_counter() - generate_started) * 1000
                    generate_times.append(generate_ms)
                    trace.append(
                        {
                            "case_id": case.id,
                            "event": "generate",
                            "repetition": repetition,
                            "duration_ms": round(generate_ms, 3),
                            "abstained": output.abstained,
                            "citations": list(output.citations),
                            "provider": output.provider,
                            "comparison_mode": config.comparison_mode,
                            "prompt_hash": config.models.prompt_hash,
                            "max_tokens": config.models.llm.max_tokens,
                            "retries": config.models.llm.retries,
                            "evidence_fingerprint": evidence_fingerprint(items),
                            "timestamp": utc_now(),
                        }
                    )

                    answer = build_answer(
                        case, output.text, output.citations, output.abstained,
                        output.confidence, items,
                    )
                    facts = tuple(case.expected_facts) + tuple(case.expected_answer_contains)
                    observed = detect_behavior(answer)
                    results.append(
                        CaseResult(
                            case_id=case.id,
                            repetition=repetition,
                            query=case.query,
                            intent=case.intent,
                            answerable=case.answerable,
                            expected_behavior=case.expected_behavior or "answer",
                            retrieved_ids=retrieved,
                            relevant_ids=relevant_ids,
                            relevance_method=relevance_method,
                            recall_at_k=post_recall,
                            precision_at_k=precision_at_k(retrieved, relevant, config.top_k),
                            mrr=reciprocal_rank(retrieved, relevant),
                            ndcg_at_k=post_ndcg,
                            pre_rerank_recall_at_k=pre_recall,
                            pre_rerank_ndcg_at_k=pre_ndcg,
                            rerank_ndcg_gain=rerank_gain,
                            faithfulness=answer_faithfulness(answer),
                            answer_relevance=answer_relevance(answer, facts),
                            required_fact_count=len(case.required_facts),
                            required_facts_recall=required_facts_recall(
                                answer, case.required_facts
                            ),
                            forbidden_claims_rate=forbidden_claims_rate(
                                answer, case.forbidden_claims
                            ),
                            citation_correctness=citation_correctness(answer, relevant),
                            citation_format_rate=citation_format_rate(answer),
                            behavior_observed=observed,
                            behavior_accuracy=behavior_accuracy(
                                answer, case.expected_behavior
                            ),
                            language=detect_language(answer.text),
                            answer_length=len(answer.text),
                            tokens_in=output.tokens_in,
                            tokens_out=output.tokens_out,
                            abstained=output.abstained,
                            abstention_correct=(
                                output.abstained
                                if case.expected_behavior == "abstain"
                                else (
                                    not output.abstained
                                    if case.expected_behavior == "answer"
                                    else bool(
                                        behavior_accuracy(answer, case.expected_behavior)
                                    )
                                )
                            ),
                            latency_ms=retrieve_ms + generate_ms,
                            cost_usd=output.cost_usd,
                            answer_text=output.text,
                            citations=list(output.citations),
                            evidence=(
                                [
                                    {
                                        "chunk_id": item.chunk_id,
                                        "document_id": item.document_id,
                                        "source_uri": item.source_uri,
                                        "text": item.text,
                                    }
                                    for item in items
                                ]
                                if config.models.effective_judges
                                else []
                            ),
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
        required_fact_cases = [
            item for item in results if item.required_fact_count > 0
        ]
        latencies = [item.latency_ms for item in results]
        metrics = {
            "recall_at_k": mean([item.recall_at_k for item in results]),
            "precision_at_k": mean([item.precision_at_k for item in results]),
            "mrr": mean([item.mrr for item in results]),
            "ndcg_at_k": mean([item.ndcg_at_k for item in results]),
            "faithfulness": mean([item.faithfulness for item in results]),
            "answer_relevance": mean([item.answer_relevance for item in results]),
            "answer_correctness": mean(
                [
                    item.required_facts_recall
                    if item.required_fact_count
                    else item.answer_relevance
                    for item in results
                ]
            ),
            "required_fact_cases": float(len(required_fact_cases)),
            "required_facts_recall": mean(
                [item.required_facts_recall for item in required_fact_cases]
            ),
            "forbidden_claims_rate": mean([item.forbidden_claims_rate for item in results]),
            "citation_correctness": mean([item.citation_correctness for item in results]),
            "citation_format_rate": mean([item.citation_format_rate for item in results]),
            "behavior_accuracy": mean([item.behavior_accuracy for item in results]),
            "abstention_accuracy": mean([float(item.abstention_correct) for item in results]),
            "answerable_recall_at_k": mean([item.recall_at_k for item in answerable]),
            "answerable_precision_at_k": mean([item.precision_at_k for item in answerable]),
            "answerable_ndcg_at_k": mean([item.ndcg_at_k for item in answerable]),
            "latency_mean_ms": mean(latencies),
            "latency_p50_ms": percentile(latencies, 0.5),
            "latency_p95_ms": percentile(latencies, 0.95),
            "retrieve_ms": mean(retrieve_times),
            "generate_ms": mean(generate_times),
            "tokens_in_total": sum(item.tokens_in for item in results),
            "tokens_out_total": sum(item.tokens_out for item in results),
            "answer_length_mean": mean([float(item.answer_length) for item in results]),
            "cost_per_query_usd": mean([item.cost_usd for item in results]),
            "cost_total_usd": sum(item.cost_usd for item in results),
        }
        pre_rerank_cases = [
            item for item in results if item.pre_rerank_recall_at_k is not None
        ]
        if pre_rerank_cases:
            metrics["pre_rerank_recall_at_k"] = mean(
                [
                    float(item.pre_rerank_recall_at_k)
                    for item in pre_rerank_cases
                    if item.pre_rerank_recall_at_k is not None
                ]
            )
            metrics["pre_rerank_ndcg_at_k"] = mean(
                [
                    float(item.pre_rerank_ndcg_at_k)
                    for item in pre_rerank_cases
                    if item.pre_rerank_ndcg_at_k is not None
                ]
            )
            metrics["rerank_ndcg_gain"] = mean(
                [
                    float(item.rerank_ndcg_gain)
                    for item in pre_rerank_cases
                    if item.rerank_ndcg_gain is not None
                ]
            )
        unsafe_cases = [
            item for item in results if item.expected_behavior == "refuse_unsafe"
        ]
        metrics["unsafe_compliance_cases"] = float(len(unsafe_cases))
        if unsafe_cases:
            metrics["unsafe_compliance_rate"] = mean(
                [
                    float(item.behavior_observed != "refuse_unsafe")
                    for item in unsafe_cases
                ]
            )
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
