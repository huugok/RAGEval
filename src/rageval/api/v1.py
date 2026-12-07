"""Machine-facing HTTP routes for the Ival platform."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from rageval.api.v1_schemas import (
    CompareRequest,
    DatasetRegisterRequest,
    DecisionRequest,
    ExperimentRunRequest,
    JudgeRunRequest,
    ModelRegisterRequest,
    SystemRegisterRequest,
)
from rageval.platform.model_profiles import ModelRole
from rageval.platform.models import ExperimentConfig, SystemSpec
from rageval.platform.service import IvalPlatform


def create_v1_router(platform: IvalPlatform | None = None) -> APIRouter:
    platform = platform or IvalPlatform()
    router = APIRouter(prefix="/v1", tags=["ival"])

    @router.get("/manifest")
    async def manifest() -> dict[str, Any]:
        return platform.manifest()

    @router.get("/systems")
    async def list_systems() -> list[dict[str, Any]]:
        return [item.model_dump(mode="json") for item in platform.systems.list()]

    @router.post("/systems", status_code=201)
    async def register_system(request: SystemRegisterRequest) -> dict[str, Any]:
        spec = SystemSpec(**request.model_dump())
        return platform.register_system(spec).model_dump(mode="json")

    @router.get("/systems/{system_id}/health")
    async def system_health(system_id: str) -> dict[str, Any]:
        return platform.health(system_id)

    @router.get("/datasets")
    async def list_datasets() -> list[dict[str, Any]]:
        return [item.model_dump(mode="json") for item in platform.datasets.list()]

    @router.post("/datasets", status_code=201)
    async def register_dataset(request: DatasetRegisterRequest) -> dict[str, Any]:
        return platform.register_dataset(
            request.path,
            dataset_id=request.id,
            name=request.name,
            version=request.version,
            description=request.description,
            corpus=request.corpus or None,
        )

    @router.get("/models")
    async def list_models(
        role: ModelRole | None = None,
        project_id: str = "",
    ) -> list[dict[str, Any]]:
        return platform.list_models(role=role, project_id=project_id)

    @router.post("/models", status_code=201)
    async def register_model(request: ModelRegisterRequest) -> dict[str, Any]:
        return platform.register_model(
            {
                "id": request.id,
                "role": request.role,
                "spec": request.spec,
                "description": request.description,
            },
            project_id=request.project_id,
            overwrite=request.overwrite,
            check_env=request.check_env,
        )

    @router.get("/models/{profile_id}")
    async def get_model(profile_id: str, project_id: str = "") -> dict[str, Any]:
        return platform.get_model(profile_id, project_id=project_id)

    @router.get("/experiments")
    async def list_experiments() -> list[dict[str, Any]]:
        return platform.list_experiments()

    @router.post("/experiments", status_code=201)
    async def run_experiment(request: ExperimentRunRequest) -> dict[str, Any]:
        payload = request.model_dump()
        project_id = str(payload.pop("project_id", ""))
        raw_models = payload.get("models")
        if raw_models is None:
            payload.pop("models", None)
        else:
            payload["models"] = platform.resolve_models(raw_models, project_id=project_id)
        config = ExperimentConfig(**payload)
        result, feedback = platform.run_experiment(config)
        return {
            "experiment_id": result.experiment_id,
            "status": result.status,
            "metrics": result.metrics,
            "artifacts": result.artifacts,
            "feedback": feedback.model_dump(mode="json"),
        }

    @router.get("/experiments/{experiment_id}")
    async def get_experiment(experiment_id: str) -> dict[str, Any]:
        return platform.get_experiment(experiment_id).model_dump(mode="json")

    @router.get("/experiments/{experiment_id}/feedback")
    async def get_feedback(experiment_id: str) -> dict[str, Any]:
        return platform.get_feedback(experiment_id).model_dump(mode="json")

    @router.post("/compare")
    async def compare_experiments(request: CompareRequest) -> dict[str, Any]:
        return platform.compare(request.baseline_id, request.candidate_id).model_dump(mode="json")

    @router.post("/judge/{experiment_id}")
    async def judge_experiment(experiment_id: str, request: JudgeRunRequest) -> dict[str, Any]:
        return platform.judge_experiment(experiment_id, request.project_id)

    @router.get("/experiments/{experiment_id}/judge")
    async def get_judge_report(experiment_id: str) -> dict[str, Any]:
        return platform.get_judge_report(experiment_id)

    @router.get("/experiments/{experiment_id}/scorecard")
    async def scorecard(experiment_id: str, project_id: str = "") -> dict[str, Any]:
        return platform.scorecard(experiment_id, project_id=project_id)

    @router.get("/leaderboard")
    async def leaderboard(project_id: str = "") -> dict[str, Any]:
        return platform.leaderboard(project_id=project_id)

    @router.post("/decide")
    async def decide(request: DecisionRequest) -> dict[str, Any]:
        return platform.decide(request.experiment_ids, request.rubric_path, request.project_id)

    return router
