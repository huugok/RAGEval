"""Tests for retrieval + reranking evaluation, deltas, diagnostics, and Markdown output."""

from __future__ import annotations

from pathlib import Path

from rageval.evaluator import evaluate_run, render_report_markdown
from rageval.models import (
    GoldenCase,
    GoldenDataset,
    GoldSpan,
    RetrievedItem,
    RunEntry,
    load_run_entries,
)

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "datasets" / "golden" / "golden.jsonl"
BASELINE_RUN = REPO / "examples" / "quickstart" / "baseline_run.jsonl"
CANDIDATE_RUN = REPO / "examples" / "quickstart" / "candidate_run.jsonl"


def test_evaluate_quickstart_runs_shows_rerank_gain_on_candidate() -> None:
    ds = GoldenDataset.load(GOLDEN)
    cand_entries = load_run_entries(CANDIDATE_RUN)
    report = evaluate_run(ds, cand_entries, ks=(1, 2, 3))

    assert report.total_cases == 10
    assert report.answerable_cases == 8
    assert report.unanswerable_cases == 2
    assert report.missing_cases == 0
    assert report.reranking is not None
    assert report.rerank_impact is not None
    assert report.reranking.mrr > report.retrieval.mrr
    assert report.rerank_impact.delta_mrr > 0.0
    assert report.rerank_impact.delta_ndcg_at_k["2"] > 0.0
    assert report.rerank_impact.promoted_to_top1 >= 2
    assert report.rerank_impact.lost_in_rerank_case_ids == []
    assert report.retrieval.latency_p50_ms is not None
    assert report.reranking.latency_p95_ms is not None

    md = render_report_markdown(report)
    assert "## Retrieval & Reranking Metrics" in md
    assert "### Reranker Impact" in md


def test_evaluate_detects_reranker_regression_and_lost_in_rerank() -> None:
    ds = GoldenDataset(
        cases=(
            GoldenCase(
                id="q1",
                query="¿Cuánto cubre el agua?",
                gold_spans=(
                    GoldSpan(
                        document_id="policy",
                        text="La póliza cubre daños por agua hasta 1000 EUR.",
                    ),
                ),
            ),
        )
    )
    entries = [
        RunEntry(
            case_id="q1",
            retrieved=(
                RetrievedItem(
                    text="La póliza cubre daños por agua hasta 1000 EUR.",
                    document_id="policy",
                ),
                RetrievedItem(text="Otro texto sin relación.", document_id="expenses"),
            ),
            # Reranker mistakenly drops the relevant chunk!
            reranked=(RetrievedItem(text="Otro texto sin relación.", document_id="expenses"),),
        )
    ]
    report = evaluate_run(ds, entries, ks=(1, 3))
    assert report.rerank_impact is not None
    assert report.rerank_impact.lost_in_rerank_case_ids == ["q1"]
    assert report.rerank_impact.degraded_cases == 1
    codes = {finding.code for finding in report.diagnostics}
    assert "reranker_regression" in codes
    assert "low_recall" in codes


def test_evaluate_retrieval_only_and_missing_case_diagnostic() -> None:
    ds = GoldenDataset.load(GOLDEN)
    base_entries = load_run_entries(BASELINE_RUN)
    # Strip reranked and drop one case to test retrieval-only + missing_cases diagnostic.
    partial = [
        entry.model_copy(update={"reranked": None})
        for entry in base_entries
        if entry.case_id != "q08"
    ]
    report = evaluate_run(ds, partial, ks=(1, 3))
    assert report.reranking is None
    assert report.rerank_impact is None
    assert report.missing_cases == 1
    assert any(f.code == "missing_cases" and "q08" in f.case_ids for f in report.diagnostics)
