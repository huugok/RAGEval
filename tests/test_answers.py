"""Tests for delegated answer review preparation and score import with root-cause attribution."""

from __future__ import annotations

from pathlib import Path

import pytest

from rageval.answers import (
    import_answer_reviews,
    load_answer_reviews,
    prepare_answer_review,
    render_answer_bundle_markdown,
)
from rageval.errors import ValidationError
from rageval.evaluator import evaluate_run, render_report_markdown
from rageval.models import AnswerReview, GoldenDataset, load_run_entries

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "datasets" / "golden" / "golden.jsonl"
BASELINE_RUN = REPO / "examples" / "quickstart" / "baseline_run.jsonl"
CANDIDATE_RUN = REPO / "examples" / "quickstart" / "candidate_run.jsonl"
REVIEWS = REPO / "examples" / "quickstart" / "answer_reviews.jsonl"


def test_prepare_answer_review_tags_gold_chunks_and_renders_markdown() -> None:
    ds = GoldenDataset.load(GOLDEN)
    entries = load_run_entries(CANDIDATE_RUN)
    bundle = prepare_answer_review(ds, entries, max_context=3)

    assert bundle.total_items == 10
    assert "correctness" in bundle.rubric
    q03 = next(item for item in bundle.items if item.case_id == "q03")
    assert q03.context_stage == "reranked"
    assert q03.gold_spans_covered == 2
    assert q03.total_gold_spans == 2
    assert q03.context_used[0].matches_gold is True
    assert q03.context_used[2].matches_gold is False

    md = render_answer_bundle_markdown(bundle)
    assert "# Answer Review Bundle" in md
    assert "UNANSWERABLE" in md
    assert "(GOLD)" in md


def test_import_answer_reviews_attributes_retrieval_vs_generation_failures() -> None:
    ds = GoldenDataset.load(GOLDEN)
    base_report = evaluate_run(ds, load_run_entries(BASELINE_RUN), ks=(1, 2, 3))
    reviews = [
        # q02 had full coverage at K=3 in baseline, yet failed -> generation failure.
        AnswerReview(
            case_id="q02",
            correctness=1,
            faithfulness=2,
            completeness=1,
            verdict="fail",
            rationale="Missed annual limit even though chunk #3 contained it.",
        ),
        # q03 missed the second gold span completely in baseline -> retrieval failure.
        AnswerReview(
            case_id="q03",
            correctness=0,
            faithfulness=0,
            completeness=1,
            verdict="fail",
            rationale="Hallucinated 24h token expiry because auth chunk was not retrieved.",
        ),
        # q01 retrieved all gold spans and answered accurately -> pass.
        AnswerReview(
            case_id="q01",
            correctness=2,
            faithfulness=2,
            completeness=2,
            verdict="pass",
            rationale="Accurate and grounded.",
        ),
        # q10 unanswerable but hallucinated -> generation failure.
        AnswerReview(
            case_id="q10",
            correctness=0,
            faithfulness=0,
            completeness=0,
            verdict="fail",
            rationale="Invented international remote work policy instead of abstaining.",
        ),
    ]
    updated = import_answer_reviews(base_report, reviews)
    assert updated.answer_summary is not None
    summary = updated.answer_summary
    assert summary.reviewed_cases == 4
    assert summary.pass_rate == 0.25
    assert summary.fail_rate == 0.75
    assert summary.retrieval_ok_and_answer_pass == 1
    assert summary.retrieval_ok_but_answer_fail == 2
    assert summary.retrieval_miss_and_answer_fail == 1
    assert sorted(summary.generation_failure_case_ids) == ["q02", "q10"]
    assert summary.retrieval_failure_case_ids == ["q03"]

    md = render_report_markdown(updated)
    assert "## Answer Quality" in md


def test_import_rejects_unknown_case_ids() -> None:
    ds = GoldenDataset.load(GOLDEN)
    cand_report = evaluate_run(ds, load_run_entries(CANDIDATE_RUN), ks=(1, 2, 3))
    loaded = load_answer_reviews(REVIEWS)
    assert len(loaded) == 10
    bad = [
        AnswerReview(
            case_id="q999",
            correctness=2,
            faithfulness=2,
            completeness=2,
            verdict="pass",
        )
    ]
    with pytest.raises(ValidationError, match="unknown case_id"):
        import_answer_reviews(cand_report, bad)
