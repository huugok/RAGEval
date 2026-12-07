"""Facade used by the CLI and HTTP API to drive the whole platform."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from rageval.evaluation.judge import (
    CalibrationLabel,
    calibrate_report,
    evaluate_experiment,
)
from rageval.logging import get_logger
from rageval.platform.adapters import make_adapter
from rageval.platform.comparison import compare
from rageval.platform.dataset_factory import DatasetFactory
from rageval.platform.errors import NotFoundError, ValidationError
from rageval.platform.feedback import build_feedback
from rageval.platform.model_profiles import (
    ModelProfile,
    ModelRegistry,
    ModelRole,
    resolve_model_ref,
    resolve_models_config,
    validate_model_spec,
    validate_models_config,
)
from rageval.platform.models import (
    ComparisonResult,
    ExperimentConfig,
    ExperimentResult,
    FeedbackReport,
    ModelsConfig,
    ModelSpec,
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
from rageval.platform.sweep import SweepMatrix, load_sweep_matrix, run_sweep

logger = get_logger(__name__)

MANIFEST: dict[str, Any] = {
    "name": "ival",
    "version": "1.0.0",
    "description": "Agent-native RAG evaluation and benchmarking platform",
    "schema_version": "1.0",
    "interfaces": ["cli", "http"],
    "workflow": [
        "ival projects init <id> --corpus <dir> --language <lang> to create a project",
        "ival datasets synthesize <project> --n 150 --generator-json <model> (or template)",
        "ival datasets validate <project> && ival datasets review <project>",
        "ival datasets freeze <project> --split 60/40 --seed 7 to lock dev/test",
        "ival models register / list / get to manage reusable model profiles",
        "POST /v1/systems (or `ival systems register`) to register a RAG system",
        "`ival sweep --matrix candidates.yaml --project <project> --split dev` to benchmark models",
        "POST /v1/experiments to run a single evaluation",
        "GET /v1/experiments/{id}/feedback for actionable findings",
        "POST /v1/compare to diff two experiment ids with paired bootstrap",
        "GET /v1/experiments/{id}/scorecard for rubric scoring + 95% CIs",
        "GET /v1/leaderboard to rank candidates on quality/cost/latency Pareto",
        "POST /v1/decide for a deterministic winner or tie",
        "POST /v1/judge/{id} to evaluate answers with the configured LLM judge/panel",
        "GET /v1/experiments/{id}/judge for cached pointwise verdicts",
        "`ival judge calibrate` to measure agreement with human labels",
        "`ival tui` to inspect results interactively in the terminal (or `--print`)",
    ],
    "endpoints": [
        "GET /v1/manifest",
        "GET /v1/systems",
        "POST /v1/systems",
        "GET /v1/systems/{id}/health",
        "GET /v1/datasets",
        "POST /v1/datasets",
        "GET /v1/models",
        "POST /v1/models",
        "GET /v1/models/{id}",
        "GET /v1/experiments",
        "POST /v1/experiments",
        "GET /v1/experiments/{id}",
        "GET /v1/experiments/{id}/feedback",
        "POST /v1/compare",
        "GET /v1/experiments/{id}/scorecard",
        "GET /v1/leaderboard",
        "POST /v1/decide",
        "POST /v1/judge/{experiment_id}",
        "GET /v1/experiments/{id}/judge",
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
        self.models = ModelRegistry(self.root, self.projects)
        self.dataset_factory = DatasetFactory(self.projects)
        self.store = ExperimentStore(self.root)
        self.reports = ReportStore(self.root)
        self.runner = ExperimentRunner(self.systems, self.datasets)

    def _apply_project_calibration(self, report: dict[str, Any], project_id: str) -> dict[str, Any]:
        calibration = self.reports.get_judge_calibration(project_id, report["judge_hash"])
        report["reliability"] = (
            calibration["reliability"]
            if calibration
            else {
                "status": "uncalibrated",
                "reliable": False,
                "cohen_kappa": None,
                "by_dimension": {},
                "label_count": 0,
            }
        )
        report["calibration_project_id"] = project_id
        return report

    def _rubric_path(self, rubric_path: str, project_id: str) -> str:
        if rubric_path:
            return rubric_path
        if not project_id:
            return ""
        project = self.projects.get(project_id)
        path = self.projects.project_dir(project_id) / "rubric" / f"{project.rubric_version}.yaml"
        if not path.is_file():
            raise NotFoundError(f"project rubric not found: {path}")
        return str(path)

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

    def register_model(
        self,
        profile: ModelProfile | dict[str, Any],
        *,
        project_id: str = "",
        overwrite: bool = False,
        check_env: bool = True,
    ) -> dict[str, Any]:
        saved = self.models.register(
            profile,
            project_id=project_id,
            overwrite=overwrite,
            check_env=check_env,
        )
        return saved.model_dump(mode="json")

    def register_models_file(
        self,
        path: str | Path,
        *,
        project_id: str = "",
        overwrite: bool = False,
        check_env: bool = True,
    ) -> list[dict[str, Any]]:
        saved = self.models.register_file(
            path,
            project_id=project_id,
            overwrite=overwrite,
            check_env=check_env,
        )
        return [item.model_dump(mode="json") for item in saved]

    def list_models(
        self,
        *,
        role: ModelRole | None = None,
        project_id: str = "",
    ) -> list[dict[str, Any]]:
        return [
            item.model_dump(mode="json")
            for item in self.models.list(role=role, project_id=project_id)
        ]

    def get_model(self, profile_id: str, *, project_id: str = "") -> dict[str, Any]:
        return self.models.get(profile_id, project_id=project_id).model_dump(mode="json")

    def resolve_model(
        self,
        ref: str | dict[str, Any] | ModelSpec,
        *,
        role: ModelRole,
        project_id: str = "",
        validate: bool = False,
        check_env: bool = False,
    ) -> ModelSpec:
        spec = resolve_model_ref(
            ref, role=role, registry=self.models, project_id=project_id
        )
        if validate:
            validate_model_spec(spec, role=role, check_env=check_env)
        return spec

    def resolve_models(
        self,
        raw: dict[str, Any] | ModelsConfig,
        *,
        project_id: str = "",
        validate: bool = False,
        check_env: bool = False,
        strict_provider: bool = True,
    ) -> ModelsConfig:
        resolved = resolve_models_config(raw, self.models, project_id=project_id)
        if validate:
            validate_models_config(
                resolved, check_env=check_env, strict_provider=strict_provider
            )
        return resolved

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
        generator: ModelSpec | str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        resolved_generator: ModelSpec | None = None
        if generator is not None:
            resolved_generator = self.resolve_model(
                generator,
                role="llm",
                project_id=project_id,
                validate=True,
                check_env=True,
            )
        return self.dataset_factory.synthesize(
            project_id,
            n,
            seed=seed,
            dry_run=dry_run,
            max_cost_usd=max_cost_usd,
            generator=resolved_generator,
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

    def run_experiment(self, config: ExperimentConfig) -> tuple[ExperimentResult, FeedbackReport]:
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

    def judge_experiment(self, experiment_id: str, project_id: str = "") -> dict[str, Any]:
        if project_id:
            self.projects.get(project_id)
        result = self.store.get(experiment_id)
        if not result.config.models.effective_judges:
            raise ValidationError(
                "this experiment has no judge configured",
                "rerun it with a models.judge or models.judges configuration",
            )
        dataset = self.datasets.load_cases(result.config.dataset_id)
        report = evaluate_experiment(self.root, result, dataset)
        if project_id:
            report = self._apply_project_calibration(report, project_id)
        self.reports.save_judge(report)
        return report

    def calibrate_judge(
        self,
        experiment_id: str,
        project_id: str,
        labels_path: str | Path,
    ) -> dict[str, Any]:
        self.projects.get(project_id)
        source = Path(labels_path).expanduser()
        if not source.is_file():
            raise NotFoundError(f"calibration labels not found: {source}")
        labels_content = source.read_text(encoding="utf-8")
        labels: list[CalibrationLabel] = []
        for line_number, line in enumerate(labels_content.splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                labels.append(CalibrationLabel.model_validate_json(line))
            except ValueError as exc:
                raise ValidationError(
                    f"invalid calibration label at {source}:{line_number}: {exc}"
                ) from exc
        if len(labels) < 30:
            raise ValidationError(
                f"calibration requires at least 30 human labels; got {len(labels)}",
                "add at least 30 distinct labeled cases",
            )
        if len({label.case_id for label in labels}) < 30:
            raise ValidationError("calibration requires 30 distinct manually labeled cases")
        report = self.judge_experiment(experiment_id)
        try:
            calibrated = calibrate_report(report, labels)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        reliability = {
            **calibrated["reliability"],
            "labels_hash": digest(labels_content),
        }
        calibrated["reliability"] = reliability
        calibration = {
            "project_id": project_id,
            "experiment_id": experiment_id,
            "judge_hash": report["judge_hash"],
            "reliability": reliability,
        }
        self.reports.save_judge_calibration(project_id, report["judge_hash"], calibration)
        calibrated["calibration_project_id"] = project_id
        self.reports.save_judge(calibrated)
        return calibration

    def get_judge_report(self, experiment_id: str) -> dict[str, Any]:
        report = self.reports.get_judge(experiment_id)
        if report is None:
            raise NotFoundError(
                f"no judge report for experiment '{experiment_id}'",
                "run 'ival judge run' first",
            )
        return report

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

    def scorecard(
        self,
        experiment_id: str,
        rubric_path: str = "",
        project_id: str = "",
    ) -> dict[str, Any]:
        result = self.store.get(experiment_id)
        judge_report = self.reports.get_judge(experiment_id)
        if project_id:
            self.projects.get(project_id)
            if judge_report:
                judge_report = self._apply_project_calibration(judge_report, project_id)
        card = build_scorecard(
            result,
            load_rubric(self._rubric_path(rubric_path, project_id)),
            judge_report,
        )
        self.reports.save_scorecard(card)
        return card

    def leaderboard(
        self,
        experiment_ids: Sequence[str] | None = None,
        rubric_path: str = "",
        project_id: str = "",
    ) -> dict[str, Any]:
        ids = (
            list(experiment_ids)
            if experiment_ids is not None
            else [item["experiment_id"] for item in self.store.list()]
        )
        cards = [self.scorecard(experiment_id, rubric_path, project_id) for experiment_id in ids]
        payload = build_leaderboard(cards)
        self.reports.save_leaderboard(payload)
        return payload

    def decide(
        self,
        experiment_ids: Sequence[str],
        rubric_path: str = "",
        project_id: str = "",
    ) -> dict[str, Any]:
        rubric = load_rubric(self._rubric_path(rubric_path, project_id))
        cards: list[dict[str, Any]] = []
        hashes: dict[str, str] = {}
        for experiment_id in experiment_ids:
            result = self.store.get(experiment_id)
            judge_report = self.reports.get_judge(experiment_id)
            if project_id:
                self.projects.get(project_id)
                if judge_report:
                    judge_report = self._apply_project_calibration(judge_report, project_id)
            cards.append(build_scorecard(result, rubric, judge_report))
            judge_payload: dict[str, Any] = {
                "result": result.model_dump(mode="json", exclude={"generated_at", "artifacts"}),
                "judge_report": judge_report,
            }
            if project_id and judge_report:
                calibration = self.reports.get_judge_calibration(
                    project_id, judge_report["judge_hash"]
                )
                if calibration:
                    judge_payload["calibration"] = calibration
            hashes[experiment_id] = digest(
                json.dumps(
                    judge_payload,
                    sort_keys=True,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        payload = build_decision(cards, rubric, hashes)
        self.reports.save_decision(payload)
        return payload

    def run_sweep(
        self,
        matrix: SweepMatrix | str | Path,
        *,
        project_id: str = "",
        split: Literal["dev", "test"] | None = None,
        dry_run: bool = False,
        max_cost_usd: float = 0.0,
        run_judge: bool = False,
    ) -> dict[str, Any]:
        loaded = (
            matrix
            if isinstance(matrix, SweepMatrix)
            else load_sweep_matrix(matrix, registry=self.models, project_id=project_id)
        )
        updates: dict[str, Any] = {}
        if project_id:
            updates["project_id"] = project_id
        if split is not None:
            updates["split"] = split
        if updates:
            loaded = loaded.model_copy(update=updates)
        return run_sweep(
            self,
            loaded,
            dry_run=dry_run,
            max_cost_usd=max_cost_usd,
            run_judge=run_judge,
        )

    def diagnose(self, experiment_id: str) -> FeedbackReport:
        result = self.store.get(experiment_id)
        return build_feedback(result)
