"""Comparison of two experiments with direction-aware deltas and bootstrap tests."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from rageval.platform.errors import ValidationError
from rageval.platform.models import CaseResult, ComparisonResult, ExperimentResult
from rageval.platform.stats import (
    MIN_SIGNIFICANCE_N,
    RECOMMENDED_MIN_N,
    paired_bootstrap_test,
)

LOWER_IS_BETTER = {
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_ms",
    "cost_per_query_usd",
    "cost_total_usd",
    "cost_usd",
    "forbidden_claims_rate",
    "unsafe_compliance_rate",
}
MIN_DELTA = 0.005
_PAIRED_METRICS = (
    "recall_at_k",
    "precision_at_k",
    "mrr",
    "ndcg_at_k",
    "faithfulness",
    "answer_relevance",
    "required_facts_recall",
    "forbidden_claims_rate",
    "citation_correctness",
    "behavior_accuracy",
    "latency_ms",
    "cost_usd",
)
_AGG_TO_CASE_METRIC = {
    "latency_mean_ms": "latency_ms",
    "cost_per_query_usd": "cost_usd",
}


def _case_quality(case: CaseResult) -> float:
    correctness = case.required_facts_recall if case.required_fact_count else case.answer_relevance
    return (
        0.35 * correctness
        + 0.30 * case.faithfulness
        + 0.20 * case.behavior_accuracy
        + 0.15 * case.ndcg_at_k
    )


def compare(baseline: ExperimentResult, candidate: ExperimentResult) -> ComparisonResult:
    if baseline.config.dataset_id != candidate.config.dataset_id:
        raise ValidationError(
            "experiments must use the same dataset to be comparable",
            "run both experiments against one registered dataset id",
        )
    deltas = {
        key: round(candidate.metrics.get(key, 0.0) - baseline.metrics.get(key, 0.0), 6)
        for key in sorted(set(baseline.metrics) | set(candidate.metrics))
    }

    base_map = {(c.case_id, c.repetition): c for c in baseline.cases}
    cand_map = {(c.case_id, c.repetition): c for c in candidate.cases}
    shared_keys = sorted(set(base_map) & set(cand_map))
    missing_in_candidate = sorted(set(base_map) - set(cand_map))
    missing_in_baseline = sorted(set(cand_map) - set(base_map))

    warnings: list[str] = []
    if missing_in_candidate or missing_in_baseline:
        warnings.append(
            f"mismatched case/repetition pairs: {len(missing_in_candidate)} missing in candidate, "
            f"{len(missing_in_baseline)} missing in baseline; "
            f"only {len(shared_keys)} shared pairs compared"
        )
    if baseline.config.repetitions != candidate.config.repetitions:
        warnings.append(
            f"repetition count differs (baseline={baseline.config.repetitions}, "
            f"candidate={candidate.config.repetitions})"
        )
    if len(shared_keys) < MIN_SIGNIFICANCE_N:
        warnings.append(
            f"shared sample size n={len(shared_keys)} is too small for statistical significance "
            f"(minimum n={MIN_SIGNIFICANCE_N} required)"
        )
    elif len(shared_keys) < RECOMMENDED_MIN_N:
        warnings.append(
            f"shared sample size n={len(shared_keys)} has low statistical power "
            f"(recommended n>={RECOMMENDED_MIN_N})"
        )

    statistical_deltas: dict[str, dict[str, Any]] = {}
    case_outcomes: dict[str, int] = {"wins": 0, "losses": 0, "ties": 0}
    by_intent_acc: dict[str, list[float]] = defaultdict(list)

    if shared_keys:
        for metric in _PAIRED_METRICS:
            base_vals = [float(getattr(base_map[k], metric)) for k in shared_keys]
            cand_vals = [float(getattr(cand_map[k], metric)) for k in shared_keys]
            statistical_deltas[metric] = paired_bootstrap_test(base_vals, cand_vals, seed=7)

    for key in shared_keys:
        diff = _case_quality(cand_map[key]) - _case_quality(base_map[key])
        if diff > MIN_DELTA:
            case_outcomes["wins"] += 1
        elif diff < -MIN_DELTA:
            case_outcomes["losses"] += 1
        else:
            case_outcomes["ties"] += 1
        intent = cand_map[key].intent or "default"
        by_intent_acc[intent].append(diff)

    by_intent = {
        intent: {
            "count": float(len(vals)),
            "quality_delta_mean": round(sum(vals) / len(vals), 6),
        }
        for intent, vals in sorted(by_intent_acc.items())
    }

    improvements: list[str] = []
    regressions: list[str] = []
    for metric_name, delta in deltas.items():
        if abs(delta) < MIN_DELTA:
            continue
        stat_key = _AGG_TO_CASE_METRIC.get(metric_name, metric_name)
        stat = statistical_deltas.get(stat_key)
        if stat is not None and not stat["significant"]:
            continue
        better = delta < 0 if metric_name in LOWER_IS_BETTER else delta > 0
        before = baseline.metrics.get(metric_name, 0.0)
        after = candidate.metrics.get(metric_name, 0.0)
        message = f"{metric_name}: {before:.4f} -> {after:.4f}"
        (improvements if better else regressions).append(message)

    return ComparisonResult(
        baseline_id=baseline.experiment_id,
        candidate_id=candidate.experiment_id,
        deltas=deltas,
        improvements=improvements,
        regressions=regressions,
        statistical_deltas=statistical_deltas,
        case_outcomes=case_outcomes,
        by_intent=by_intent,
        warnings=warnings,
    )
