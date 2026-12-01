"""Configuration benchmarking driven by the golden dataset."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from rageval.config import RetrievalMode, Settings
from rageval.evaluation.datasets import GoldenDataset
from rageval.evaluation.runner import EvaluationReport, EvaluationRunner
from rageval.logging import get_logger

logger = get_logger(__name__)


class BenchmarkResult(BaseModel):
    label: str
    mode: RetrievalMode
    alpha: float
    reranker: str
    metrics: dict[str, float]


class Benchmark:
    """Compare retrieval/reranking configurations on one dataset."""

    def __init__(
        self,
        settings: Settings,
        dataset: GoldenDataset,
        corpus_dir: str | Path,
        *,
        top_k: int | None = None,
    ) -> None:
        self.settings = settings
        self.dataset = dataset
        self.corpus_dir = corpus_dir
        self.top_k = top_k

    def run(
        self,
        modes: tuple[RetrievalMode, ...] = ("lexical", "semantic", "hybrid"),
        alphas: tuple[float, ...] = (0.25, 0.5, 0.75),
        rerankers: tuple[str, ...] = ("none", "lexical"),
    ) -> list[BenchmarkResult]:
        results: list[BenchmarkResult] = []
        for mode in modes:
            for alpha in alphas if mode == "hybrid" else (self.settings.hybrid_alpha,):
                for reranker in rerankers:
                    settings = self.settings.model_copy(
                        update={
                            "retrieval_mode": mode,
                            "hybrid_alpha": alpha,
                            "reranker_provider": reranker,
                        }
                    )
                    report: EvaluationReport = EvaluationRunner(
                        settings, top_k=self.top_k
                    ).evaluate(self.dataset, self.corpus_dir, mode=mode)
                    results.append(
                        BenchmarkResult(
                            label=f"{mode}/a{alpha}/{reranker}",
                            mode=mode,
                            alpha=alpha,
                            reranker=reranker,
                            metrics=report.aggregates,
                        )
                    )
                    logger.info(
                        "benchmark configuration evaluated",
                        label=f"{mode}/a{alpha}/{reranker}",
                        recall=round(report.aggregates["recall_at_k"], 3),
                    )
        return results

    @staticmethod
    def summary(
        results: list[BenchmarkResult], metric: str = "recall_at_k"
    ) -> list[dict[str, object]]:
        return [
            {
                "label": result.label,
                metric: result.metrics.get(metric, 0.0),
                "answer_relevance": result.metrics.get("answer_relevance", 0.0),
                "faithfulness": result.metrics.get("faithfulness", 0.0),
                "abstention_accuracy": result.metrics.get("abstention_accuracy", 0.0),
            }
            for result in sorted(
                results, key=lambda item: item.metrics.get(metric, 0.0), reverse=True
            )
        ]
