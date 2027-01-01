"""Comprehensive statistical and paired comparison test suite."""

from __future__ import annotations

import random

import pytest

from rageval.platform.comparison import compare
from rageval.platform.models import CaseResult, ExperimentConfig, ExperimentResult
from rageval.platform.stats import (
    MIN_SIGNIFICANCE_N,
    RECOMMENDED_MIN_N,
    bootstrap_ci,
    paired_bootstrap_test,
)


def _make_cases(
    n: int,
    *,
    recall: float = 0.5,
    latency_ms: float = 10.0,
    cost_usd: float = 0.001,
    forbidden_claims_rate: float = 0.0,
    repetitions: int = 1,
) -> list[CaseResult]:
    cases: list[CaseResult] = []
    for i in range(n):
        for rep in range(repetitions):
            cases.append(
                CaseResult(
                    case_id=f"q{i:03d}",
                    repetition=rep,
                    query=f"query {i}",
                    intent="faq",
                    recall_at_k=recall,
                    ndcg_at_k=recall,
                    faithfulness=recall,
                    answer_relevance=recall,
                    behavior_accuracy=1.0,
                    latency_ms=latency_ms,
                    cost_usd=cost_usd,
                    forbidden_claims_rate=forbidden_claims_rate,
                )
            )
    return cases


def test_constant_positive_and_negative_diffs_respect_min_n() -> None:
    for n in (1, 2, 5):
        pos = paired_bootstrap_test([0.2] * n, [0.9] * n, seed=7)
        neg = paired_bootstrap_test([0.9] * n, [0.2] * n, seed=7)
        assert pos["significant"] is False
        assert neg["significant"] is False
        assert pos["p_value"] == pytest.approx(min(1.0, 2.0 * (0.5**n)), abs=1e-6)
        assert pos["underpowered"] is True
        assert pos["warning"]

    for n in (MIN_SIGNIFICANCE_N, 20):
        pos = paired_bootstrap_test([0.2] * n, [0.9] * n, seed=7)
        neg = paired_bootstrap_test([0.9] * n, [0.2] * n, seed=7)
        assert pos["significant"] is True
        assert neg["significant"] is True
        assert pos["delta"] == pytest.approx(0.7, abs=1e-6)
        assert neg["delta"] == pytest.approx(-0.7, abs=1e-6)
        assert pos["underpowered"] is (n < RECOMMENDED_MIN_N)


def test_zero_diffs_never_significant() -> None:
    for n in (0, 1, 2, 5, 10, 20, 100):
        res = paired_bootstrap_test([0.5] * n, [0.5] * n, seed=7)
        assert res["delta"] == 0.0
        assert res["p_value"] == 1.0
        assert res["significant"] is False


@pytest.mark.parametrize("n", [1, 2, 5, 10, 20, 100])
def test_sample_sizes_and_underpowered_flags(n: int) -> None:
    base = [0.4 + 0.01 * (i % 3) for i in range(n)]
    cand = [0.8 + 0.01 * (i % 3) for i in range(n)]
    res = paired_bootstrap_test(base, cand, seed=7)
    assert res["n"] == n
    assert res["underpowered"] is (n < RECOMMENDED_MIN_N)
    if n < MIN_SIGNIFICANCE_N:
        assert res["significant"] is False
        assert res["warning"]
    elif n < RECOMMENDED_MIN_N:
        assert res["warning"]
    else:
        assert res["warning"] == ""
        assert res["significant"] is True


def test_noisy_random_diffs_not_falsely_significant() -> None:
    rng = random.Random(42)
    base = [0.5 + rng.uniform(-0.3, 0.3) for _ in range(50)]
    cand = [0.5 + rng.uniform(-0.3, 0.3) for _ in range(50)]
    res = paired_bootstrap_test(base, cand, seed=7)
    assert res["significant"] is False
    assert res["p_value"] >= 0.05


def test_small_vs_large_improvements_in_compare() -> None:
    cfg = ExperimentConfig(system_id="s", dataset_id="ds")
    base = ExperimentResult(
        experiment_id="base",
        config=cfg,
        metrics={"recall_at_k": 0.500},
        cases=_make_cases(25, recall=0.500),
    )
    tiny = ExperimentResult(
        experiment_id="tiny",
        config=cfg,
        metrics={"recall_at_k": 0.501},
        cases=_make_cases(25, recall=0.501),
    )
    large = ExperimentResult(
        experiment_id="large",
        config=cfg,
        metrics={"recall_at_k": 0.850},
        cases=_make_cases(25, recall=0.850),
    )
    comp_tiny = compare(base, tiny)
    comp_large = compare(base, large)
    assert comp_tiny.improvements == []
    assert comp_tiny.case_outcomes["ties"] == 25
    assert any(item.startswith("recall_at_k:") for item in comp_large.improvements)
    assert comp_large.case_outcomes["wins"] == 25


def test_lower_is_better_regressions_detected() -> None:
    cfg = ExperimentConfig(system_id="s", dataset_id="ds")
    base = ExperimentResult(
        experiment_id="base",
        config=cfg,
        metrics={
            "latency_mean_ms": 10.0,
            "cost_per_query_usd": 0.001,
            "forbidden_claims_rate": 0.0,
        },
        cases=_make_cases(20, latency_ms=10.0, cost_usd=0.001, forbidden_claims_rate=0.0),
    )
    worse = ExperimentResult(
        experiment_id="worse",
        config=cfg,
        metrics={
            "latency_mean_ms": 50.0,
            "cost_per_query_usd": 0.010,
            "forbidden_claims_rate": 0.2,
        },
        cases=_make_cases(20, latency_ms=50.0, cost_usd=0.010, forbidden_claims_rate=0.2),
    )
    comp = compare(base, worse)
    assert any(item.startswith("latency_mean_ms:") for item in comp.regressions)
    assert any(item.startswith("cost_per_query_usd:") for item in comp.regressions)
    assert any(item.startswith("forbidden_claims_rate:") for item in comp.regressions)
    assert comp.improvements == []


def test_mismatched_cases_emit_warning() -> None:
    cfg = ExperimentConfig(system_id="s", dataset_id="ds")
    base = ExperimentResult(
        experiment_id="base",
        config=cfg,
        metrics={"recall_at_k": 0.5},
        cases=_make_cases(8, recall=0.5),
    )
    cand_cases = [
        *_make_cases(6, recall=0.9),
        CaseResult(case_id="extra_only", query="x", recall_at_k=0.9),
    ]
    cand = ExperimentResult(
        experiment_id="cand",
        config=cfg,
        metrics={"recall_at_k": 0.9},
        cases=cand_cases,
    )
    comp = compare(base, cand)
    assert any("mismatched case/repetition pairs" in w for w in comp.warnings)
    assert comp.statistical_deltas["recall_at_k"]["n"] == 6


def test_multiple_repetitions_per_case_paired_by_case_and_rep() -> None:
    cfg = ExperimentConfig(system_id="s", dataset_id="ds", repetitions=3)
    base = ExperimentResult(
        experiment_id="base",
        config=cfg,
        metrics={"recall_at_k": 0.4},
        cases=_make_cases(4, recall=0.4, repetitions=3),
    )
    cand = ExperimentResult(
        experiment_id="cand",
        config=cfg,
        metrics={"recall_at_k": 0.9},
        cases=_make_cases(4, recall=0.9, repetitions=3),
    )
    comp = compare(base, cand)
    assert comp.statistical_deltas["recall_at_k"]["n"] == 12
    assert comp.case_outcomes["wins"] == 12


def test_bootstrap_and_paired_test_reproducible_with_same_seed() -> None:
    base = [0.2, 0.4, 0.3, 0.5, 0.6, 0.1, 0.7, 0.3]
    cand = [0.5, 0.6, 0.4, 0.8, 0.7, 0.5, 0.9, 0.6]
    assert bootstrap_ci(base, seed=123) == bootstrap_ci(base, seed=123)
    assert paired_bootstrap_test(base, cand, seed=123) == paired_bootstrap_test(
        base, cand, seed=123
    )
