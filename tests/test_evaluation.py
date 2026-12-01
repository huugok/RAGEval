"""Tests for evaluation metrics, datasets and the runner."""

from __future__ import annotations

from pathlib import Path

import pytest

from rageval.config import Settings
from rageval.domain import Answer, Chunk, Citation
from rageval.evaluation import (
    EvaluationRunner,
    GoldenDataset,
    answer_faithfulness,
    answer_relevance,
    citation_correctness,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rageval.generation import RAGPipeline

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "golden" / "queries.jsonl"
CORPUS = ROOT / "datasets" / "golden" / "documents"


def test_metric_functions() -> None:
    retrieved = ["a", "b", "c", "d"]
    relevant = {"b", "d"}
    assert recall_at_k(retrieved, relevant, 4) == 1.0
    assert recall_at_k(retrieved, relevant, 2) == 0.5
    assert precision_at_k(retrieved, relevant, 4) == 0.5
    assert reciprocal_rank(retrieved, relevant) == 0.5
    assert reciprocal_rank(retrieved, {"z"}) == 0.0
    assert ndcg_at_k(retrieved, relevant, 4) < 1.0
    assert ndcg_at_k(["b", "d"], relevant, 2) == 1.0
    assert recall_at_k(retrieved, set(), 4) == 0.0
    with pytest.raises(ValueError):
        precision_at_k(retrieved, relevant, 0)


def test_answer_metrics() -> None:
    chunk = Chunk.create(document_id="d", text="daños por agua hasta 1000 EUR", ordinal=0)
    citation = Citation(
        chunk_id=chunk.id,
        document_id="d",
        source_uri="file:///d.md",
        title="d",
        quote="daños por agua hasta 1000 EUR",
    )
    answer = Answer(
        query="q",
        text=f"Los daños por agua llegan a 1000 EUR [{chunk.id}].",
        citations=[citation],
        confidence=0.9,
    )
    assert answer_faithfulness(answer) == 1.0
    assert answer_relevance(answer, ["1000 EUR", "daños por agua"]) == 1.0
    assert citation_correctness(answer, {chunk.id}) == 1.0
    assert citation_correctness(answer, {"otro"}) == 0.0
    abstained = Answer(query="q", text="No lo sé", abstained=True, abstention_reason="no_results")
    assert answer_faithfulness(abstained) == 0.0


def test_golden_dataset_validates_and_loads() -> None:
    dataset = GoldenDataset.load(DATASET)
    assert len(dataset.cases) == 15
    assert any(not case.answerable for case in dataset.cases)
    assert len({case.id for case in dataset.cases}) == len(dataset.cases)
    with pytest.raises(ValueError):
        GoldenDataset.load(ROOT / "datasets" / "golden" / "missing.jsonl")


def test_runner_produces_reproducible_report(tmp_path: Path) -> None:
    settings = Settings(storage_backend="memory", log_json=False, hybrid_alpha=0.5)
    dataset = GoldenDataset.load(DATASET)
    runner = EvaluationRunner(settings, top_k=5)
    report = runner.evaluate(dataset, CORPUS)
    assert len(report.cases) == 15
    assert set(report.aggregates) >= {
        "recall_at_k",
        "precision_at_k",
        "mrr",
        "ndcg_at_k",
        "faithfulness",
        "answer_relevance",
        "citation_correctness",
        "abstention_accuracy",
        "answerable_recall_at_k",
        "latency_p95_ms",
        "cost_per_query_usd",
    }
    assert 0.0 <= report.aggregates["recall_at_k"] <= 1.0
    assert report.aggregates["abstention_accuracy"] >= 0.5

    destination = tmp_path / "report.json"
    EvaluationRunner.save(report, destination)
    reloaded = type(report).model_validate_json(destination.read_text(encoding="utf-8"))
    assert reloaded.aggregates == report.aggregates


def test_relevant_chunk_resolution() -> None:
    settings = Settings(storage_backend="memory")
    pipeline = RAGPipeline(settings)
    import asyncio

    asyncio.run(pipeline.ingest(CORPUS))
    dataset = GoldenDataset.load(DATASET)
    relevant = EvaluationRunner.relevant_chunks(dataset.cases[0], pipeline)
    assert relevant
    assert all(
        "daños por agua" in pipeline.store.chunks[chunk_id].text.casefold()
        or "incendio" in pipeline.store.chunks[chunk_id].text.casefold()
        for chunk_id in relevant
    )
