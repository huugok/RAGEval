"""Deterministic retrieval & reranking evaluator with diagnostics and Markdown rendering."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from rageval.corpus import CorpusDocument, load_corpus_documents
from rageval.errors import ValidationError
from rageval.metrics import (
    full_coverage_at_k,
    hit_rate_at_k,
    mean,
    mrr,
    ndcg_at_k,
    percentile,
    precision_at_k,
    span_recall_at_k,
)
from rageval.models import (
    CaseEvaluation,
    CaseStageResult,
    DiagnosticFinding,
    EvaluationReport,
    GoldenCase,
    GoldenDataset,
    GoldSpan,
    RerankImpact,
    RetrievedItem,
    RunEntry,
    StageMetrics,
    sha256_text,
)
from rageval.relevance import match_items_to_spans, resolve_span_text

DEFAULT_KS = (1, 3, 5, 10)


def _normalize_ks(ks: Sequence[int]) -> list[int]:
    cleaned = sorted({int(k) for k in ks if int(k) >= 1})
    if not cleaned:
        raise ValidationError("ks must contain at least one positive integer")
    return cleaned


def _primary_k(ks: Sequence[int]) -> int:
    if 5 in ks:
        return 5
    return ks[-1]


def _run_sha256(entries: Sequence[RunEntry]) -> str:
    canonical = "\n".join(
        entry.model_dump_json(exclude_none=True)
        for entry in sorted(entries, key=lambda item: item.case_id)
    )
    return sha256_text(canonical)


def _evaluate_stage_case(
    resolved_spans: Sequence[tuple[GoldSpan, str]],
    items: Sequence[RetrievedItem],
    ks: Sequence[int],
    overlap_threshold: float,
) -> CaseStageResult:
    match = match_items_to_spans(resolved_spans, items, threshold=overlap_threshold)
    spans_only = [span for span, _ in resolved_spans]
    matched_spans = sum(1 for rank in match.span_first_rank if rank is not None)
    return CaseStageResult(
        item_count=len(items),
        matched_span_count=matched_spans,
        total_span_count=len(resolved_spans),
        first_hit_rank=match.first_hit_rank,
        mrr=round(mrr(match), 6),
        recall_at_k={str(k): round(span_recall_at_k(match, k), 6) for k in ks},
        hit_rate_at_k={str(k): round(hit_rate_at_k(match, k), 6) for k in ks},
        full_coverage_at_k={str(k): round(full_coverage_at_k(match, k), 6) for k in ks},
        ndcg_at_k={str(k): round(ndcg_at_k(match, spans_only, k), 6) for k in ks},
        precision_at_k={str(k): round(precision_at_k(match, k), 6) for k in ks},
        matched_chunk_indices=match.matched_chunk_indices,
    )


def _aggregate_stage(
    results: Sequence[CaseStageResult],
    ks: Sequence[int],
    latencies: Sequence[float],
) -> StageMetrics:
    return StageMetrics(
        case_count=len(results),
        mrr=round(mean([item.mrr for item in results]), 6),
        recall_at_k={
            str(k): round(mean([item.recall_at_k[str(k)] for item in results]), 6) for k in ks
        },
        hit_rate_at_k={
            str(k): round(mean([item.hit_rate_at_k[str(k)] for item in results]), 6) for k in ks
        },
        full_coverage_at_k={
            str(k): round(mean([item.full_coverage_at_k[str(k)] for item in results]), 6)
            for k in ks
        },
        ndcg_at_k={
            str(k): round(mean([item.ndcg_at_k[str(k)] for item in results]), 6) for k in ks
        },
        precision_at_k={
            str(k): round(mean([item.precision_at_k[str(k)] for item in results]), 6) for k in ks
        },
        latency_p50_ms=round(percentile(latencies, 0.50), 3) if latencies else None,
        latency_p95_ms=round(percentile(latencies, 0.95), 3) if latencies else None,
    )


def _resolve_case_spans(
    case: GoldenCase,
    documents: Sequence[CorpusDocument],
) -> list[tuple[GoldSpan, str]]:
    resolved: list[tuple[GoldSpan, str]] = []
    for span in case.gold_spans:
        text = resolve_span_text(span, documents)
        if not text:
            raise ValidationError(
                f"gold span for case '{case.id}' (doc '{span.document_id}') has no resolvable text",
                "pass --corpus <corpus_dir> or include literal 'text' in gold_spans",
            )
        resolved.append((span, text))
    return resolved


def _build_diagnostics(
    *,
    retrieval: StageMetrics,
    reranking: StageMetrics | None,
    rerank_impact: RerankImpact | None,
    cases: Sequence[CaseEvaluation],
    primary_k: int,
    missing_case_ids: list[str],
) -> list[DiagnosticFinding]:
    findings: list[DiagnosticFinding] = []
    k_key = str(primary_k)
    active = reranking or retrieval
    stage_label = "reranking" if reranking is not None else "retrieval"

    if missing_case_ids:
        findings.append(
            DiagnosticFinding(
                code="missing_cases",
                severity="high",
                title="Golden cases missing from run output",
                detail=(
                    f"{len(missing_case_ids)} golden case(s) were not present in the run JSONL."
                ),
                metric_values={"missing_cases": float(len(missing_case_ids))},
                case_ids=missing_case_ids[:20],
                suggestion="Ensure your RAG runner executes and logs every case_id in the dataset.",
            )
        )

    recall = active.recall_at_k[k_key]
    if active.case_count > 0 and recall < 0.85:
        failed = [
            case.case_id
            for case in cases
            if case.answerable
            and not case.missing_from_run
            and (case.reranking or case.retrieval) is not None
            and (case.reranking or case.retrieval).recall_at_k[k_key] < 1.0  # type: ignore[union-attr]
        ]
        findings.append(
            DiagnosticFinding(
                code="low_recall",
                severity="high" if recall < 0.7 else "medium",
                title=f"Relevant documentation excerpts missed in top-{primary_k} ({stage_label})",
                detail=(
                    f"Span Recall@{primary_k} is {recall:.3f} (target >= 0.850). "
                    "Required gold spans are missing from the candidate chunks."
                ),
                metric_values={f"recall_at_{primary_k}": recall, "mrr": active.mrr},
                case_ids=failed[:20],
                suggestion=(
                    "Increase retrieval top-K, combine BM25 + dense hybrid search, "
                    "or review chunk size/boundaries."
                ),
            )
        )

    multi_span_cases = [
        case
        for case in cases
        if case.answerable
        and not case.missing_from_run
        and (case.reranking or case.retrieval) is not None
        and (case.reranking or case.retrieval).total_span_count > 1  # type: ignore[union-attr]
    ]
    if multi_span_cases:
        incomplete = [
            case.case_id
            for case in multi_span_cases
            if (case.reranking or case.retrieval).full_coverage_at_k[k_key] < 1.0  # type: ignore[union-attr]
        ]
        if incomplete:
            ratio = 1.0 - (len(incomplete) / len(multi_span_cases))
            if ratio < 0.8:
                findings.append(
                    DiagnosticFinding(
                        code="incomplete_multi_span",
                        severity="medium",
                        title=f"Multi-excerpt questions miss partial evidence in top-{primary_k}",
                        detail=(
                            f"Only {ratio:.1%} of multi-span questions retrieved ALL required "
                            f"documentation parts within top-{primary_k}."
                        ),
                        metric_values={f"multi_span_full_coverage_at_{primary_k}": round(ratio, 4)},
                        case_ids=incomplete[:20],
                        suggestion=(
                            "Use query decomposition / multi-query retrieval or diversify "
                            "top-K results across documents (e.g. MMR)."
                        ),
                    )
                )

    if active.case_count > 0 and recall >= 0.85 and active.mrr < 0.7:
        low_mrr = [
            case.case_id
            for case in cases
            if case.answerable
            and not case.missing_from_run
            and (case.reranking or case.retrieval) is not None
            and (case.reranking or case.retrieval).mrr < 0.5  # type: ignore[union-attr]
        ]
        findings.append(
            DiagnosticFinding(
                code="poor_ranking",
                severity="medium",
                title=f"Gold excerpts are retrieved but ranked too low ({stage_label})",
                detail=(
                    f"Recall@{primary_k} is {recall:.3f}, but MRR is only {active.mrr:.3f}. "
                    "Relevant chunks appear below irrelevant ones."
                ),
                metric_values={f"recall_at_{primary_k}": recall, "mrr": active.mrr},
                case_ids=low_mrr[:20],
                suggestion="Add or tune a cross-encoder reranker or adjust hybrid fusion weights.",
            )
        )

    if rerank_impact is not None and (
        rerank_impact.delta_mrr < -0.01
        or rerank_impact.delta_ndcg_at_k[k_key] < -0.01
        or rerank_impact.lost_in_rerank_case_ids
    ):
        findings.append(
            DiagnosticFinding(
                code="reranker_regression",
                severity="high" if rerank_impact.lost_in_rerank_case_ids else "medium",
                title="Reranker hurts ranking or drops retrieved gold excerpts",
                detail=(
                    f"ΔMRR={rerank_impact.delta_mrr:+.3f}, "
                    f"ΔnDCG@{primary_k}={rerank_impact.delta_ndcg_at_k[k_key]:+.3f}, "
                    f"lost_in_rerank={len(rerank_impact.lost_in_rerank_case_ids)} case(s)."
                ),
                metric_values={
                    "delta_mrr": rerank_impact.delta_mrr,
                    f"delta_ndcg_at_{primary_k}": rerank_impact.delta_ndcg_at_k[k_key],
                    f"delta_recall_at_{primary_k}": rerank_impact.delta_recall_at_k[k_key],
                },
                case_ids=(rerank_impact.lost_in_rerank_case_ids or rerank_impact.degraded_case_ids)[
                    :20
                ],
                suggestion=(
                    "Inspect reranker model/language match, widen candidate pool before "
                    "reranking, or relax score cutoffs."
                ),
            )
        )

    precision = active.precision_at_k[k_key]
    if active.case_count > 0 and precision < 0.2:
        findings.append(
            DiagnosticFinding(
                code="low_precision",
                severity="low",
                title=f"High context noise in top-{primary_k} ({stage_label})",
                detail=(
                    f"Precision@{primary_k} is {precision:.3f}; most chunks passed to generation "
                    "do not match any gold excerpt."
                ),
                metric_values={f"precision_at_{primary_k}": precision},
                case_ids=[],
                suggestion="Tighten rerank score threshold or reduce final top-K sent to the LLM.",
            )
        )

    return findings


def _group_breakdown(
    cases: Sequence[CaseEvaluation],
    key_fn: str,
    primary_k: int,
) -> dict[str, dict[str, float]]:
    k_key = str(primary_k)
    buckets: dict[str, list[CaseStageResult]] = defaultdict(list)
    for case in cases:
        if not case.answerable or case.missing_from_run:
            continue
        stage = case.reranking or case.retrieval
        if stage is None:
            continue
        group_name = str(getattr(case, key_fn))
        buckets[group_name].append(stage)
    output: dict[str, dict[str, float]] = {}
    for group_name in sorted(buckets):
        items = buckets[group_name]
        output[group_name] = {
            "count": float(len(items)),
            "mrr": round(mean([item.mrr for item in items]), 4),
            f"recall_at_{primary_k}": round(mean([item.recall_at_k[k_key] for item in items]), 4),
            f"full_coverage_at_{primary_k}": round(
                mean([item.full_coverage_at_k[k_key] for item in items]), 4
            ),
            f"ndcg_at_{primary_k}": round(mean([item.ndcg_at_k[k_key] for item in items]), 4),
        }
    return output


def evaluate_run(
    dataset: GoldenDataset,
    run_entries: Sequence[RunEntry],
    *,
    corpus_dir: str | Path | None = None,
    ks: Sequence[int] = DEFAULT_KS,
    overlap_threshold: float = 0.6,
) -> EvaluationReport:
    """Evaluate retrieval and (optional) reranking quality over a golden dataset."""
    if not 0.0 < overlap_threshold <= 1.0:
        raise ValidationError("overlap_threshold must be in (0.0, 1.0]")
    norm_ks = _normalize_ks(ks)
    primary_k = _primary_k(norm_ks)
    k_key = str(primary_k)

    documents: list[CorpusDocument] = (
        load_corpus_documents(corpus_dir) if corpus_dir is not None and str(corpus_dir) else []
    )
    by_id = {entry.case_id: entry for entry in run_entries}

    retrieval_results: list[CaseStageResult] = []
    rerank_results: list[CaseStageResult] = []
    retrieval_latencies: list[float] = []
    rerank_latencies: list[float] = []
    cases_out: list[CaseEvaluation] = []
    missing_ids: list[str] = []

    improved_cases = 0
    degraded_cases = 0
    unchanged_cases = 0
    promoted_to_top1 = 0
    lost_in_rerank_ids: list[str] = []
    degraded_ids: list[str] = []

    for case in dataset.cases:
        entry = by_id.get(case.id)
        if entry is None:
            missing_ids.append(case.id)
            cases_out.append(
                CaseEvaluation(
                    case_id=case.id,
                    query=case.query,
                    type=case.type,
                    difficulty=case.difficulty,
                    answerable=case.answerable,
                    missing_from_run=True,
                )
            )
            continue

        if entry.retrieval_ms is not None:
            retrieval_latencies.append(entry.retrieval_ms)
        if entry.rerank_ms is not None:
            rerank_latencies.append(entry.rerank_ms)

        if not case.answerable:
            cases_out.append(
                CaseEvaluation(
                    case_id=case.id,
                    query=case.query,
                    type=case.type,
                    difficulty=case.difficulty,
                    answerable=False,
                    has_answer=bool(entry.answer and entry.answer.strip()),
                )
            )
            continue

        resolved_spans = _resolve_case_spans(case, documents)
        ret_res = _evaluate_stage_case(resolved_spans, entry.retrieved, norm_ks, overlap_threshold)
        retrieval_results.append(ret_res)

        rer_res: CaseStageResult | None = None
        delta_mrr_val: float | None = None
        delta_ndcg_val: float | None = None
        lost = False

        if entry.reranked is not None:
            rer_res = _evaluate_stage_case(
                resolved_spans, entry.reranked, norm_ks, overlap_threshold
            )
            rerank_results.append(rer_res)
            delta_mrr_val = round(rer_res.mrr - ret_res.mrr, 6)
            delta_ndcg_val = round(rer_res.ndcg_at_k[k_key] - ret_res.ndcg_at_k[k_key], 6)
            if delta_ndcg_val > 1e-6 or delta_mrr_val > 1e-6:
                improved_cases += 1
            elif delta_ndcg_val < -1e-6 or delta_mrr_val < -1e-6:
                degraded_cases += 1
                degraded_ids.append(case.id)
            else:
                unchanged_cases += 1

            if (ret_res.first_hit_rank is None or ret_res.first_hit_rank > 1) and (
                rer_res.first_hit_rank == 1
            ):
                promoted_to_top1 += 1

            if rer_res.recall_at_k[k_key] < ret_res.recall_at_k[k_key] - 1e-6:
                lost = True
                lost_in_rerank_ids.append(case.id)

        cases_out.append(
            CaseEvaluation(
                case_id=case.id,
                query=case.query,
                type=case.type,
                difficulty=case.difficulty,
                answerable=True,
                retrieval=ret_res,
                reranking=rer_res,
                delta_mrr=delta_mrr_val,
                delta_ndcg_at_primary_k=delta_ndcg_val,
                lost_in_rerank=lost,
                has_answer=bool(entry.answer and entry.answer.strip()),
            )
        )

    retrieval_agg = _aggregate_stage(retrieval_results, norm_ks, retrieval_latencies)
    rerank_agg: StageMetrics | None = None
    rerank_impact: RerankImpact | None = None

    if rerank_results:
        rerank_agg = _aggregate_stage(rerank_results, norm_ks, rerank_latencies)
        # Compute paired deltas strictly over cases that have BOTH retrieval and reranking.
        paired_ret = [
            c.retrieval
            for c in cases_out
            if c.answerable and c.retrieval is not None and c.reranking is not None
        ]
        paired_rer = [
            c.reranking
            for c in cases_out
            if c.answerable and c.retrieval is not None and c.reranking is not None
        ]
        ret_paired_agg = _aggregate_stage(paired_ret, norm_ks, [])
        rer_paired_agg = _aggregate_stage(paired_rer, norm_ks, [])
        rerank_impact = RerankImpact(
            primary_k=primary_k,
            delta_mrr=round(rer_paired_agg.mrr - ret_paired_agg.mrr, 6),
            delta_recall_at_k={
                str(k): round(
                    rer_paired_agg.recall_at_k[str(k)] - ret_paired_agg.recall_at_k[str(k)], 6
                )
                for k in norm_ks
            },
            delta_hit_rate_at_k={
                str(k): round(
                    rer_paired_agg.hit_rate_at_k[str(k)] - ret_paired_agg.hit_rate_at_k[str(k)], 6
                )
                for k in norm_ks
            },
            delta_full_coverage_at_k={
                str(k): round(
                    rer_paired_agg.full_coverage_at_k[str(k)]
                    - ret_paired_agg.full_coverage_at_k[str(k)],
                    6,
                )
                for k in norm_ks
            },
            delta_ndcg_at_k={
                str(k): round(
                    rer_paired_agg.ndcg_at_k[str(k)] - ret_paired_agg.ndcg_at_k[str(k)], 6
                )
                for k in norm_ks
            },
            delta_precision_at_k={
                str(k): round(
                    rer_paired_agg.precision_at_k[str(k)] - ret_paired_agg.precision_at_k[str(k)],
                    6,
                )
                for k in norm_ks
            },
            improved_cases=improved_cases,
            degraded_cases=degraded_cases,
            unchanged_cases=unchanged_cases,
            promoted_to_top1=promoted_to_top1,
            lost_in_rerank_case_ids=lost_in_rerank_ids,
            degraded_case_ids=degraded_ids,
        )

    diagnostics = _build_diagnostics(
        retrieval=retrieval_agg,
        reranking=rerank_agg,
        rerank_impact=rerank_impact,
        cases=cases_out,
        primary_k=primary_k,
        missing_case_ids=missing_ids,
    )

    answerable_total = sum(1 for c in dataset.cases if c.answerable)
    return EvaluationReport(
        dataset_sha256=dataset.content_sha256,
        run_sha256=_run_sha256(run_entries),
        ks=norm_ks,
        primary_k=primary_k,
        overlap_threshold=overlap_threshold,
        total_cases=len(dataset.cases),
        answerable_cases=answerable_total,
        unanswerable_cases=len(dataset.cases) - answerable_total,
        evaluated_cases=len(dataset.cases) - len(missing_ids),
        missing_cases=len(missing_ids),
        retrieval=retrieval_agg,
        reranking=rerank_agg,
        rerank_impact=rerank_impact,
        by_type=_group_breakdown(cases_out, "type", primary_k),
        by_difficulty=_group_breakdown(cases_out, "difficulty", primary_k),
        diagnostics=diagnostics,
        cases=cases_out,
    )


def render_report_markdown(report: EvaluationReport) -> str:
    """Render a concise Markdown summary of an EvaluationReport."""
    lines = [
        "# RAGEval Evaluation Report",
        "",
        f"- **Dataset SHA-256:** `{report.dataset_sha256[:12]}`",
        f"- **Run SHA-256:** `{report.run_sha256[:12]}`",
        f"- **Cases:** {report.evaluated_cases}/{report.total_cases} "
        f"({report.answerable_cases} answerable, {report.unanswerable_cases} unanswerable)",
        f"- **Primary K:** {report.primary_k} · **Overlap threshold:** {report.overlap_threshold}",
        "",
        "## Retrieval & Reranking Metrics",
        "",
    ]

    if report.reranking is not None and report.rerank_impact is not None:
        lines.append("| Metric | Retrieval | Reranking | Delta |")
        lines.append("| --- | ---: | ---: | ---: |")
        lines.append(
            f"| MRR | {report.retrieval.mrr:.3f} | {report.reranking.mrr:.3f} | "
            f"{report.rerank_impact.delta_mrr:+.3f} |"
        )
        for k in report.ks:
            kk = str(k)
            lines.append(
                f"| Span Recall@{k} | {report.retrieval.recall_at_k[kk]:.3f} | "
                f"{report.reranking.recall_at_k[kk]:.3f} | "
                f"{report.rerank_impact.delta_recall_at_k[kk]:+.3f} |"
            )
            lines.append(
                f"| Hit@{k} | {report.retrieval.hit_rate_at_k[kk]:.3f} | "
                f"{report.reranking.hit_rate_at_k[kk]:.3f} | "
                f"{report.rerank_impact.delta_hit_rate_at_k[kk]:+.3f} |"
            )
            lines.append(
                f"| Full Coverage@{k} | {report.retrieval.full_coverage_at_k[kk]:.3f} | "
                f"{report.reranking.full_coverage_at_k[kk]:.3f} | "
                f"{report.rerank_impact.delta_full_coverage_at_k[kk]:+.3f} |"
            )
            lines.append(
                f"| nDCG@{k} | {report.retrieval.ndcg_at_k[kk]:.3f} | "
                f"{report.reranking.ndcg_at_k[kk]:.3f} | "
                f"{report.rerank_impact.delta_ndcg_at_k[kk]:+.3f} |"
            )
            lines.append(
                f"| Precision@{k} | {report.retrieval.precision_at_k[kk]:.3f} | "
                f"{report.reranking.precision_at_k[kk]:.3f} | "
                f"{report.rerank_impact.delta_precision_at_k[kk]:+.3f} |"
            )
        lines.extend(
            [
                "",
                "### Reranker Impact",
                f"- Improved: **{report.rerank_impact.improved_cases}** · "
                f"Degraded: **{report.rerank_impact.degraded_cases}** · "
                f"Unchanged: **{report.rerank_impact.unchanged_cases}** · "
                f"Promoted to #1: **{report.rerank_impact.promoted_to_top1}**",
            ]
        )
        if report.rerank_impact.lost_in_rerank_case_ids:
            lost = ", ".join(report.rerank_impact.lost_in_rerank_case_ids)
            lines.append(f"- Lost in rerank: `{lost}`")
    else:
        lines.append("| Metric | Retrieval |")
        lines.append("| --- | ---: |")
        lines.append(f"| MRR | {report.retrieval.mrr:.3f} |")
        for k in report.ks:
            kk = str(k)
            lines.append(f"| Span Recall@{k} | {report.retrieval.recall_at_k[kk]:.3f} |")
            lines.append(f"| Hit@{k} | {report.retrieval.hit_rate_at_k[kk]:.3f} |")
            lines.append(f"| Full Coverage@{k} | {report.retrieval.full_coverage_at_k[kk]:.3f} |")
            lines.append(f"| nDCG@{k} | {report.retrieval.ndcg_at_k[kk]:.3f} |")
            lines.append(f"| Precision@{k} | {report.retrieval.precision_at_k[kk]:.3f} |")

    if report.answer_summary is not None:
        ans = report.answer_summary
        lines.extend(
            [
                "",
                "## Answer Quality (Evaluated by Developer Model)",
                "",
                f"- Reviewed: **{ans.reviewed_cases}** · Pass: **{ans.pass_rate:.1%}** · "
                f"Partial: **{ans.partial_rate:.1%}** · Fail: **{ans.fail_rate:.1%}**",
                f"- Mean rubric (0-2): correctness={ans.mean_correctness:.2f}, "
                f"faithfulness={ans.mean_faithfulness:.2f}, "
                f"completeness={ans.mean_completeness:.2f}",
                f"- Root cause: retrieval OK + answer fail = "
                f"**{ans.retrieval_ok_but_answer_fail}** (generation), "
                f"retrieval miss + answer fail = **{ans.retrieval_miss_and_answer_fail}** "
                "(retrieval)",
            ]
        )

    if report.diagnostics:
        lines.extend(["", "## Diagnostics", ""])
        for finding in report.diagnostics:
            lines.append(f"- **[{finding.severity.upper()}] `{finding.code}`:** {finding.detail}")
            if finding.suggestion:
                lines.append(f"  - *Suggestion:* {finding.suggestion}")

    return "\n".join(lines) + "\n"
