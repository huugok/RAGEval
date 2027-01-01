"""Statistical A/B comparison between two RAGEval EvaluationReports."""

from __future__ import annotations

from collections.abc import Callable

from rageval.errors import ValidationError
from rageval.metrics import mean
from rageval.models import (
    CaseEvaluation,
    CaseStageResult,
    CompareVerdict,
    ComparisonReport,
    EvaluationReport,
    MetricDiff,
)
from rageval.stats import paired_bootstrap_test

_VERDICT_SCORE = {"pass": 1.0, "partial": 0.5, "fail": 0.0}


def _compare_series(
    metric: str,
    baseline_vals: list[float],
    candidate_vals: list[float],
    *,
    min_effect: float,
    seed: int,
) -> MetricDiff:
    test = paired_bootstrap_test(baseline_vals, candidate_vals, seed=seed)
    delta = float(test["delta"])
    significant = bool(test["significant"])
    if significant and delta >= min_effect:
        verdict: CompareVerdict = "improved"
    elif significant and delta <= -min_effect:
        verdict = "regressed"
    else:
        verdict = "tie"

    wins = sum(1 for b, c in zip(baseline_vals, candidate_vals, strict=True) if c - b > 1e-9)
    losses = sum(1 for b, c in zip(baseline_vals, candidate_vals, strict=True) if b - c > 1e-9)
    ties = len(baseline_vals) - wins - losses

    return MetricDiff(
        metric=metric,
        baseline=round(mean(baseline_vals), 6),
        candidate=round(mean(candidate_vals), 6),
        delta=round(delta, 6),
        ci_low=float(test["ci_low"]),
        ci_high=float(test["ci_high"]),
        p_value=float(test["p_value"]),
        significant=significant,
        verdict=verdict,
        wins=wins,
        losses=losses,
        ties=ties,
        n=int(test["n"]),
        underpowered=bool(test["underpowered"]),
        warning=str(test["warning"]),
    )


def _k_extractor(
    getter: Callable[[CaseStageResult], dict[str, float]],
    key: str,
) -> Callable[[CaseStageResult], float]:
    def extract(stage: CaseStageResult) -> float:
        return getter(stage)[key]

    return extract


def _stage_comparisons(
    paired: list[tuple[CaseStageResult, CaseStageResult]],
    ks: list[int],
    *,
    min_effect: float,
    seed: int,
) -> list[MetricDiff]:
    if not paired:
        return []
    specs: list[tuple[str, Callable[[CaseStageResult], float]]] = [
        ("mrr", lambda s: s.mrr),
    ]
    for k in ks:
        kk = str(k)
        specs.extend(
            [
                (f"recall_at_{k}", _k_extractor(lambda s: s.recall_at_k, kk)),
                (f"hit_rate_at_{k}", _k_extractor(lambda s: s.hit_rate_at_k, kk)),
                (f"full_coverage_at_{k}", _k_extractor(lambda s: s.full_coverage_at_k, kk)),
                (f"ndcg_at_{k}", _k_extractor(lambda s: s.ndcg_at_k, kk)),
                (f"precision_at_{k}", _k_extractor(lambda s: s.precision_at_k, kk)),
            ]
        )

    diffs: list[MetricDiff] = []
    for idx, (name, extractor) in enumerate(specs):
        base_vals = [extractor(base) for base, _ in paired]
        cand_vals = [extractor(cand) for _, cand in paired]
        diffs.append(
            _compare_series(
                name,
                base_vals,
                cand_vals,
                min_effect=min_effect,
                seed=seed + idx,
            )
        )
    return diffs


def compare_reports(
    baseline: EvaluationReport,
    candidate: EvaluationReport,
    *,
    min_effect: float = 0.02,
    seed: int = 7,
) -> ComparisonReport:
    """Compare two EvaluationReports using paired bootstrap tests per case."""
    if baseline.dataset_sha256 != candidate.dataset_sha256:
        raise ValidationError(
            "cannot compare reports evaluated on different datasets "
            f"({baseline.dataset_sha256[:12]} vs {candidate.dataset_sha256[:12]})",
            "evaluate both runs against the exact same golden dataset file",
        )
    common_ks = sorted(set(baseline.ks) & set(candidate.ks))
    if not common_ks:
        raise ValidationError("baseline and candidate reports share no common K values")
    primary_k = 5 if 5 in common_ks else common_ks[-1]
    k_key = str(primary_k)

    base_cases = {c.case_id: c for c in baseline.cases}
    cand_cases = {c.case_id: c for c in candidate.cases}
    shared_ids = sorted(set(base_cases) & set(cand_cases))

    paired_retrieval: list[tuple[CaseStageResult, CaseStageResult]] = []
    paired_rerank: list[tuple[CaseStageResult, CaseStageResult]] = []
    paired_answers: list[tuple[CaseEvaluation, CaseEvaluation]] = []
    case_ndcg_deltas: list[tuple[str, float]] = []

    for cid in shared_ids:
        b = base_cases[cid]
        c = cand_cases[cid]
        if b.missing_from_run or c.missing_from_run:
            continue
        if b.answerable and c.answerable and b.retrieval is not None and c.retrieval is not None:
            paired_retrieval.append((b.retrieval, c.retrieval))
        if b.answerable and c.answerable and b.reranking is not None and c.reranking is not None:
            paired_rerank.append((b.reranking, c.reranking))

        b_active = b.reranking or b.retrieval
        c_active = c.reranking or c.retrieval
        if b.answerable and c.answerable and b_active is not None and c_active is not None:
            delta = c_active.ndcg_at_k[k_key] - b_active.ndcg_at_k[k_key]
            if abs(delta) > 1e-6:
                case_ndcg_deltas.append((cid, delta))

        if b.answer_review is not None and c.answer_review is not None:
            paired_answers.append((b, c))

    if not paired_retrieval and not paired_answers:
        raise ValidationError(
            "no overlapping evaluated cases found between baseline and candidate reports"
        )

    retrieval_diffs = _stage_comparisons(
        paired_retrieval, common_ks, min_effect=min_effect, seed=seed
    )
    rerank_diffs = _stage_comparisons(
        paired_rerank, common_ks, min_effect=min_effect, seed=seed + 100
    )

    answer_diffs: list[MetricDiff] = []
    if paired_answers:
        answer_diffs = [
            _compare_series(
                "answer_pass_score",
                [
                    _VERDICT_SCORE[b.answer_review.verdict]
                    for b, _ in paired_answers
                    if b.answer_review
                ],
                [
                    _VERDICT_SCORE[c.answer_review.verdict]
                    for _, c in paired_answers
                    if c.answer_review
                ],
                min_effect=min_effect,
                seed=seed + 200,
            ),
            _compare_series(
                "answer_correctness",
                [float(b.answer_review.correctness) for b, _ in paired_answers if b.answer_review],
                [float(c.answer_review.correctness) for _, c in paired_answers if c.answer_review],
                min_effect=min_effect,
                seed=seed + 201,
            ),
            _compare_series(
                "answer_faithfulness",
                [float(b.answer_review.faithfulness) for b, _ in paired_answers if b.answer_review],
                [float(c.answer_review.faithfulness) for _, c in paired_answers if c.answer_review],
                min_effect=min_effect,
                seed=seed + 202,
            ),
        ]

    active_diffs = rerank_diffs or retrieval_diffs
    key_names = {"mrr", f"recall_at_{primary_k}", f"ndcg_at_{primary_k}"}
    key_verdicts = [d.verdict for d in active_diffs if d.metric in key_names]
    if "regressed" in key_verdicts and "improved" not in key_verdicts:
        overall: CompareVerdict = "regressed"
    elif "improved" in key_verdicts and "regressed" not in key_verdicts:
        overall = "improved"
    else:
        overall = "tie"

    stage_name = "reranking" if rerank_diffs else "retrieval"
    key_parts = [
        f"{d.metric}: {d.delta:+.3f} ({d.verdict})" for d in active_diffs if d.metric in key_names
    ]
    summary = f"Overall {overall} on {stage_name} (K={primary_k}): " + ", ".join(key_parts)

    improved_ids = [
        cid
        for cid, delta in sorted(case_ndcg_deltas, key=lambda x: x[1], reverse=True)
        if delta > 0
    ][:10]
    regressed_ids = [
        cid for cid, delta in sorted(case_ndcg_deltas, key=lambda x: x[1]) if delta < 0
    ][:10]

    return ComparisonReport(
        dataset_sha256=baseline.dataset_sha256,
        baseline_run_sha256=baseline.run_sha256,
        candidate_run_sha256=candidate.run_sha256,
        primary_k=primary_k,
        min_effect=min_effect,
        seed=seed,
        paired_cases=len(paired_retrieval) or len(paired_answers),
        overall_verdict=overall,
        summary=summary,
        retrieval=retrieval_diffs,
        reranking=rerank_diffs,
        answers=answer_diffs,
        top_improved_case_ids=improved_ids,
        top_regressed_case_ids=regressed_ids,
    )
