"""Facade used by the CLI and HTTP API to drive the whole platform."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rageval.logging import get_logger
from rageval.platform.adapters import make_adapter
from rageval.platform.comparison import compare
from rageval.platform.dataset_factory import DatasetFactory
from rageval.platform.feedback import build_feedback
from rageval.platform.models import (
    ComparisonResult,
    ExperimentConfig,
    ExperimentResult,
    FeedbackReport,
    SystemSpec,
    digest,
)
from rageval.platform.projects import ProjectRegistry
from rageval.platform.registry import (
    DatasetRegistry,
    ExperimentStore,
    SystemRegistry,
    default_root,
)
from rageval.platform.runner import ExperimentRunner
from rageval.platform.scoring import (
    ReportStore,
    build_decision,
    build_leaderboard,
    build_scorecard,
    load_rubric,
)

logger = get_logger(__name__)

MANIFEST: dict[str, Any] = {
    "name": "ival",
    "version": "1.0.0",
    "description": "Agent-native RAG evaluation and benchmarking platform",
    "schema_version": "1.0",
    "interfaces": ["cli", "http"],
    "workflow": [
        "POST /v1/systems (or `ival systems register`) to register a RAG system",
        "POST /v1/datasets (or `ival datasets register`) to register a dataset",
        "POST /v1/experiments to run an evaluation",
        "GET /v1/experiments/{id}/feedback for actionable findings",
        "POST /v1/compare to diff two experiment ids",
        "GET /v1/experiments/{id}/scorecard for rubric scoring",
        "GET /v1/leaderboard to rank candidates",
        "POST /v1/decide for a deterministic winner or tie",
    ],
    "endpoints": [
        "GET /v1/manifest",
        "GET /v1/systems",
        "POST /v1/systems",
        "GET /v1/systems/{id}/health",
        "GET /v1/datasets",
        "POST /v1/datasets",
        "GET /v1/experiments",
        "POST /v1/experiments",
        "GET /v1/experiments/{id}",
        "GET /v1/experiments/{id}/feedback",
        "POST /v1/compare",
        "GET /v1/experiments/{id}/scorecard",
        "GET /v1/leaderboard",
        "POST /v1/decide",
    ],
    "error_codes": [
        "validation_error",
        "not_found",
        "adapter_error",
        "experiment_error",
    ],
    "exit_codes": {"success": 0, "validation": 2, "runtime": 3, "not_found": 4},
}


class IvalPlatform:
    """Single entry point for agent-driven evaluation workflows."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or default_root()
        self.systems = SystemRegistry(self.root)
        self.datasets = DatasetRegistry(self.root)
        self.projects = ProjectRegistry(self.root)
        self.dataset_factory = DatasetFactory(self.projects)
        self.store = ExperimentStore(self.root)
        self.reports = ReportStore(self.root)
        self.runner = ExperimentRunner(self.systems, self.datasets)

    @staticmethod
    def manifest() -> dict[str, Any]:
        return MANIFEST

    def register_system(self, spec: SystemSpec) -> SystemSpec:
        return self.systems.register(spec)

    def health(self, system_id: str) -> dict[str, Any]:
        spec = self.systems.get(system_id)
        adapter = make_adapter(spec)
        return {"system_id": system_id, **adapter.health().model_dump()}

    def init_project(
        self,
        project_id: str,
        corpus: str | Path,
        *,
        name: str = "",
        language: str = "es",
        domain: str = "",
        seed: int = 7,
        budget_usd: float = 0.0,
    ) -> dict[str, Any]:
        spec = self.projects.init(
            project_id,
            corpus,
            name=name,
            language=language,
            domain=domain,
            seed=seed,
            budget_usd=budget_usd,
        )
        return spec.model_dump(mode="json")

    def list_projects(self) -> list[dict[str, Any]]:
        return [item.model_dump(mode="json") for item in self.projects.list()]

    def ingest_corpus(self, project_id: str) -> dict[str, Any]:
        return self.dataset_factory.ingest(project_id)

    def synthesize_dataset(
        self,
        project_id: str,
        n: int = 250,
        *,
        seed: int | None = None,
        dry_run: bool = False,
        max_cost_usd: float = 0.0,
    ) -> dict[str, Any]:
        return self.dataset_factory.synthesize(
            project_id, n, seed=seed, dry_run=dry_run, max_cost_usd=max_cost_usd
        )

    def validate_dataset(self, project_id: str) -> dict[str, Any]:
        return self.dataset_factory.validate(project_id)

    def review_dataset(
        self,
        project_id: str,
        decisions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return self.dataset_factory.review(project_id, decisions)

    def freeze_dataset(
        self,
        project_id: str,
        *,
        split: str = "60/40",
        seed: int | None = None,
    ) -> dict[str, Any]:
        return self.dataset_factory.freeze(project_id, split=split, seed=seed)

    def dataset_coverage(self, project_id: str) -> dict[str, Any]:
        return self.dataset_factory.coverage(project_id)

    def import_logs(self, project_id: str, path: str | Path) -> dict[str, Any]:
        return self.dataset_factory.import_logs(project_id, path)

    def register_dataset(
        self,
        path: str | Path,
        *,
        dataset_id: str,
        name: str = "",
        version: str = "1.0",
        description: str = "",
        corpus: str | Path | None = None,
    ) -> dict[str, Any]:
        spec = self.datasets.register(
            path,
            dataset_id=dataset_id,
            name=name,
            version=version,
            description=description,
            corpus=corpus,
        )
        return spec.model_dump(mode="json")

    def run_experiment(
        self, config: ExperimentConfig
    ) -> tuple[ExperimentResult, FeedbackReport]:
        result, trace = self.runner.run(config)
        feedback = build_feedback(result)
        self.store.save(result, feedback, trace)
        logger.info(
            "experiment saved",
            experiment_id=result.experiment_id,
            status=result.status,
            artifacts=result.artifacts,
        )
        return result, feedback

    def get_experiment(self, experiment_id: str) -> ExperimentResult:
        return self.store.get(experiment_id)

    def get_feedback(self, experiment_id: str) -> FeedbackReport:
        return self.store.get_feedback(experiment_id)

    def list_experiments(self) -> list[dict[str, Any]]:
        return self.store.list()

    def compare(self, baseline_id: str, candidate_id: str) -> ComparisonResult:
        return compare(
            self.store.get(baseline_id),
            self.store.get(candidate_id),
        )

    def scorecard(self, experiment_id: str, rubric_path: str = "") -> dict[str, Any]:
        result = self.store.get(experiment_id)
        card = build_scorecard(result, load_rubric(rubric_path))
        self.reports.save_scorecard(card)
        return card

    def leaderboard(
        self,
        experiment_ids: Sequence[str] | None = None,
        rubric_path: str = "",
    ) -> dict[str, Any]:
        ids = (
            list(experiment_ids)
            if experiment_ids is not None
            else [item["experiment_id"] for item in self.store.list()]
        )
        cards = [self.scorecard(experiment_id, rubric_path) for experiment_id in ids]
        payload = build_leaderboard(cards)
        self.reports.save_leaderboard(payload)
        return payload

    def decide(
        self,
        experiment_ids: Sequence[str],
        rubric_path: str = "",
    ) -> dict[str, Any]:
        rubric = load_rubric(rubric_path)
        cards: list[dict[str, Any]] = []
        hashes: dict[str, str] = {}
        for experiment_id in experiment_ids:
            result = self.store.get(experiment_id)
            cards.append(build_scorecard(result, rubric))
            hashes[experiment_id] = digest(
                result.model_dump_json(exclude={"generated_at", "artifacts"})
            )
        payload = build_decision(cards, rubric, hashes)
        self.reports.save_decision(payload)
        return payload

    def diagnose(self, experiment_id: str) -> FeedbackReport:
        result = self.store.get(experiment_id)
        return build_feedback(result)
