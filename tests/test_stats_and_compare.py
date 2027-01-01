"""Tests for stdlib bootstrap statistics and paired A/B report comparisons."""

from __future__ import annotations

from pathlib import Path

import pytest

from rageval.compare import compare_reports
from rageval.errors import ValidationError
from rageval.evaluator import evaluate_run
from rageval.models import GoldenCase, GoldenDataset, GoldSpan, load_run_entries
from rageval.stats import bootstrap_ci, paired_bootstrap_test

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "datasets" / "golden" / "golden.jsonl"
BASELINE_RUN = REPO / "examples" / "quickstart" / "baseline_run.jsonl"
CANDIDATE_RUN = REPO / "examples" / "quickstart" / "candidate_run.jsonl"


def test_bootstrap_ci_is_deterministic() -> None:
    vals = [0.2, 0.5, 0.8, 0.9, 1.0, 0.7]
    ci1 = bootstrap_ci(vals, seed=7)
    ci2 = bootstrap_ci(vals, seed=7)
    assert ci1 == ci2
    assert ci1["low"] <= ci1["mean"] <= ci1["high"]


def test_paired_bootstrap_respects_small_n_guard_and_detects_real_gain() -> None:
    # n=4 is below MIN_SIGNIFICANCE_N=6 -> never significant.
    small = paired_bootstrap_test([0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], seed=7)
    assert small["significant"] is False
    assert small["underpowered"] is True

    # n=8 constant positive difference -> exact sign test p = 2 * 0.5**8 < 0.05.
    clear = paired_bootstrap_test([0.2] * 8, [0.9] * 8, seed=7)
    assert clear["significant"] is True
    assert clear["delta"] == pytest.approx(0.7)

    # Identical series -> tie.
    same = paired_bootstrap_test([0.5, 0.8, 0.3, 0.9, 0.6, 0.4], [0.5, 0.8, 0.3, 0.9, 0.6, 0.4])
    assert same["significant"] is False
    assert same["delta"] == 0.0


def test_compare_reports_detects_candidate_improvement_and_identical_tie() -> None:
    ds = GoldenDataset.load(GOLDEN)
    base_report = evaluate_run(ds, load_run_entries(BASELINE_RUN), ks=(1, 2, 3))
    cand_report = evaluate_run(ds, load_run_entries(CANDIDATE_RUN), ks=(1, 2, 3))

    diff = compare_reports(base_report, cand_report, min_effect=0.02, seed=7)
    assert diff.overall_verdict == "improved"
    assert diff.paired_cases == 8
    assert diff.top_improved_case_ids
    assert diff.top_regressed_case_ids == []

    # Comparing a report to itself must declare a tie.
    self_diff = compare_reports(base_report, base_report, min_effect=0.02, seed=7)
    assert self_diff.overall_verdict == "tie"
    assert all(d.verdict == "tie" for d in self_diff.reranking)


def test_compare_rejects_mismatched_datasets() -> None:
    ds1 = GoldenDataset.load(GOLDEN)
    ds2 = GoldenDataset(
        cases=(
            GoldenCase(
                id="q01",
                query="Different question",
                gold_spans=(GoldSpan(document_id="policy", text="daños por agua hasta 1000 EUR"),),
            ),
        )
    )
    r1 = evaluate_run(ds1, load_run_entries(BASELINE_RUN), ks=(1, 3))
    r2 = evaluate_run(ds2, load_run_entries(BASELINE_RUN), ks=(1, 3))
    with pytest.raises(ValidationError, match="different datasets"):
        compare_reports(r1, r2)
