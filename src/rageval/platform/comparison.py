"""Comparison of two experiments with direction-aware deltas."""

from __future__ import annotations

from rageval.platform.errors import ValidationError
from rageval.platform.models import ComparisonResult, ExperimentResult

LOWER_IS_BETTER = {
    "latency_mean_ms",
    "latency_p95_ms",
    "cost_per_query_usd",
    "cost_total_usd",
}
MIN_DELTA = 0.005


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
    improvements: list[str] = []
    regressions: list[str] = []
    for key, delta in deltas.items():
        if abs(delta) < MIN_DELTA:
            continue
        better = delta < 0 if key in LOWER_IS_BETTER else delta > 0
        before = baseline.metrics.get(key, 0.0)
        after = candidate.metrics.get(key, 0.0)
        message = f"{key}: {before:.4f} -> {after:.4f}"
        (improvements if better else regressions).append(message)
    return ComparisonResult(
        baseline_id=baseline.experiment_id,
        candidate_id=candidate.experiment_id,
        deltas=deltas,
        improvements=improvements,
        regressions=regressions,
    )
