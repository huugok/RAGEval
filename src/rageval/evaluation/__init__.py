"""Evaluation package."""

from rageval.evaluation.benchmark import Benchmark, BenchmarkResult
from rageval.evaluation.datasets import (
    GoldenCase,
    GoldenDataset,
    GoldSpan,
    RequiredFact,
    Review,
    Turn,
)
from rageval.evaluation.metrics import (
    answer_faithfulness,
    answer_relevance,
    citation_correctness,
    mean,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rageval.evaluation.runner import CaseResult, EvaluationReport, EvaluationRunner

__all__ = [
    "Benchmark",
    "BenchmarkResult",
    "CaseResult",
    "EvaluationReport",
    "EvaluationRunner",
    "GoldSpan",
    "GoldenCase",
    "GoldenDataset",
    "RequiredFact",
    "Review",
    "Turn",
    "answer_faithfulness",
    "answer_relevance",
    "citation_correctness",
    "mean",
    "ndcg_at_k",
    "percentile",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
