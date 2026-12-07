"""Agent-first candidate matrix sweep with dry-run, budget cap and resume."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from rageval.platform.errors import ValidationError
from rageval.platform.identity import code_revision
from rageval.platform.model_profiles import (
    ModelRegistry,
    resolve_model_ref,
    resolve_models_config,
    validate_models_config,
)
from rageval.platform.models import ExperimentConfig, ModelsConfig, ModelSpec

if TYPE_CHECKING:
    from rageval.platform.service import IvalPlatform


class SweepCandidate(BaseModel):
    """One candidate configuration inside a sweep matrix."""

    name: str
    retrieval_mode: Literal["lexical", "semantic", "hybrid"] | None = None
    reranker: Literal["none", "lexical", "cohere", "cross_encoder", "http"] | None = None
    top_k: int | None = Field(default=None, ge=1, le=100)
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    min_rerank_score: float | None = Field(default=None, ge=0.0, le=1.0)
    repetitions: int | None = Field(default=None, ge=1, le=10)
    comparison_mode: Literal["end_to_end", "fixed_retrieval", "gold_context"] | None = None
    retrieval_system_id: str | None = None
    models: dict[str, Any] = Field(default_factory=dict)


class SweepMatrix(BaseModel):
    """Matrix of RAG configurations to evaluate and compare on quality, cost and latency."""

    system_id: str
    dataset_id: str = ""
    project_id: str = ""
    split: Literal["dev", "test"] = "dev"
    top_k: int = Field(default=10, ge=1, le=100)
    gold_span_overlap: float = Field(default=0.6, ge=0.0, le=1.0)
    comparison_mode: Literal["end_to_end", "fixed_retrieval", "gold_context"] = "end_to_end"
    retrieval_system_id: str = ""
    retrieval_mode: Literal["lexical", "semantic", "hybrid"] = "hybrid"
    reranker: Literal["none", "lexical", "cohere", "cross_encoder", "http"] = "lexical"
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    min_rerank_score: float = Field(default=0.0, ge=0.0, le=1.0)
    repetitions: int = Field(default=1, ge=1, le=10)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    candidates: list[SweepCandidate] = Field(default_factory=list)
    embeddings: list[ModelSpec] = Field(default_factory=list)
    rerankers: list[ModelSpec] = Field(default_factory=list)
    llms: list[ModelSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def ensure_candidates(self) -> SweepMatrix:
        if not self.candidates and not (self.embeddings or self.rerankers or self.llms):
            raise ValueError("sweep matrix needs 'candidates' or at least one grid list")
        return self

    def expanded_candidates(self) -> list[SweepCandidate]:
        if self.candidates:
            return list(self.candidates)
        emb_list: list[ModelSpec | None] = list(self.embeddings) if self.embeddings else [None]
        rr_list: list[ModelSpec | None] = list(self.rerankers) if self.rerankers else [None]
        llm_list: list[ModelSpec | None] = list(self.llms) if self.llms else [None]
        expanded: list[SweepCandidate] = []
        for emb, rr, llm in itertools.product(emb_list, rr_list, llm_list):
            parts: list[str] = []
            models_patch: dict[str, Any] = {}
            reranker_kind: Literal["none", "lexical", "cohere", "cross_encoder", "http"] | None = (
                None
            )
            if emb is not None:
                dim = emb.parameters.get("dimensions", emb.parameters.get("dimension"))
                parts.append(f"emb={emb.model}" + (f"@{dim}" if dim else ""))
                models_patch["embedding"] = emb.model_dump()
            if rr is not None:
                parts.append(f"rr={rr.provider}:{rr.model}")
                models_patch["reranker"] = rr.model_dump()
                if rr.provider in {"none", "lexical", "cohere", "cross_encoder", "http"}:
                    reranker_kind = rr.provider  # type: ignore[assignment]
            if llm is not None:
                effort = llm.parameters.get("reasoning_effort", llm.parameters.get("effort"))
                parts.append(f"llm={llm.model}" + (f"({effort})" if effort else ""))
                models_patch["llm"] = llm.model_dump()
            expanded.append(
                SweepCandidate(
                    name=" | ".join(parts) or "default",
                    reranker=reranker_kind,
                    models=models_patch,
                )
            )
        return expanded


def _resolve_candidate_models(
    raw_models: Any,
    registry: ModelRegistry,
    *,
    project_id: str = "",
) -> Any:
    if not isinstance(raw_models, dict):
        return raw_models
    resolved = dict(raw_models)
    for role_key in ("llm", "embedding", "reranker", "judge"):
        if role_key in resolved and resolved[role_key] is not None:
            resolved[role_key] = resolve_model_ref(
                resolved[role_key],
                role=role_key,
                registry=registry,
                project_id=project_id,
            ).model_dump()
    if "judges" in resolved and isinstance(resolved["judges"], list):
        resolved["judges"] = [
            resolve_model_ref(
                item,
                role="judge",
                registry=registry,
                project_id=project_id,
            ).model_dump()
            for item in resolved["judges"]
        ]
    return resolved


def load_sweep_matrix(
    path: str | Path,
    *,
    registry: ModelRegistry | None = None,
    project_id: str = "",
) -> SweepMatrix:
    source = Path(path).expanduser()
    if not source.is_file():
        raise ValidationError(f"sweep matrix not found: {source}")
    raw = source.read_text(encoding="utf-8")
    data = json.loads(raw) if source.suffix.lower() == ".json" else yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise ValidationError("sweep matrix must be a JSON or YAML object")
    effective_project = project_id or str(data.get("project_id", ""))
    if registry is not None:
        data = dict(data)
        if "models" in data and data["models"] is not None:
            data["models"] = resolve_models_config(
                data["models"], registry, project_id=effective_project
            )
        for list_key, role in (
            ("embeddings", "embedding"),
            ("rerankers", "reranker"),
            ("llms", "llm"),
        ):
            if list_key in data and isinstance(data[list_key], list):
                data[list_key] = [
                    resolve_model_ref(
                        item,
                        role=role,  # type: ignore[arg-type]
                        registry=registry,
                        project_id=effective_project,
                    )
                    for item in data[list_key]
                ]
        if "candidates" in data and isinstance(data["candidates"], list):
            resolved_candidates: list[Any] = []
            for cand in data["candidates"]:
                if isinstance(cand, dict) and "models" in cand and cand["models"] is not None:
                    cand_copy = dict(cand)
                    cand_copy["models"] = _resolve_candidate_models(
                        cand_copy["models"], registry, project_id=effective_project
                    )
                    resolved_candidates.append(cand_copy)
                else:
                    resolved_candidates.append(cand)
            data["candidates"] = resolved_candidates
    return SweepMatrix.model_validate(data)


def _merge_models(
    base: ModelsConfig,
    patch: dict[str, Any],
    *,
    registry: ModelRegistry | None = None,
    project_id: str = "",
) -> ModelsConfig:
    if not patch:
        return base
    merged = base.model_dump()
    for key, value in patch.items():
        if key in {"llm", "embedding", "reranker", "judge"}:
            if registry is not None and (
                isinstance(value, str)
                or (isinstance(value, dict) and ("profile" in value or "extends" in value))
            ):
                merged[key] = resolve_model_ref(
                    value,
                    role=key,  # type: ignore[arg-type]
                    registry=registry,
                    project_id=project_id,
                ).model_dump()
            elif isinstance(value, dict):
                merged[key] = {**merged.get(key, {}), **value}
            else:
                merged[key] = value
        elif key == "judges" and registry is not None and isinstance(value, list):
            merged[key] = [
                resolve_model_ref(
                    item, role="judge", registry=registry, project_id=project_id
                ).model_dump()
                for item in value
            ]
        else:
            merged[key] = value
    if "judge_hash" not in patch:
        merged["judge_hash"] = ""
    if "prompt_hash" not in patch:
        merged["prompt_hash"] = ""
    return ModelsConfig.model_validate(merged)


def _resolve_dataset_id(platform: IvalPlatform, matrix: SweepMatrix) -> str:
    if matrix.dataset_id:
        return matrix.dataset_id
    if not matrix.project_id:
        raise ValidationError(
            "sweep matrix requires dataset_id or project_id",
            "pass --project or set dataset_id in the matrix",
        )
    spec = platform.projects.get(matrix.project_id)
    split_path = (
        platform.projects.project_dir(matrix.project_id)
        / "datasets"
        / "v1"
        / f"{matrix.split}.jsonl"
    )
    if not split_path.is_file():
        raise ValidationError(
            f"frozen {matrix.split} split not found for project '{matrix.project_id}'",
            "run 'ival datasets freeze' first",
        )
    dataset_id = f"{matrix.project_id}-v1-{matrix.split}"
    existing_ids = {item.id for item in platform.datasets.list()}
    if dataset_id not in existing_ids:
        platform.register_dataset(
            split_path,
            dataset_id=dataset_id,
            name=f"{spec.name} ({matrix.split})",
            corpus=spec.corpus_source,
        )
    return dataset_id


def _estimate_candidate_cost(config: ExperimentConfig, case_count: int) -> float:
    llm = config.models.llm
    est_in = 500
    est_out = config.models.llm.max_tokens or 200
    per_call = (
        est_in / 1000 * llm.input_price_per_1k + est_out / 1000 * llm.output_price_per_1k
    )
    return round(per_call * case_count * config.repetitions, 6)


def run_sweep(
    platform: IvalPlatform,
    matrix: SweepMatrix,
    *,
    dry_run: bool = False,
    max_cost_usd: float = 0.0,
    run_judge: bool = False,
) -> dict[str, Any]:
    if max_cost_usd < 0:
        raise ValidationError("max_cost_usd must be >= 0")
    dataset_id = _resolve_dataset_id(platform, matrix)
    dataset = platform.datasets.get(dataset_id)
    system = platform.systems.get(matrix.system_id)
    candidates = matrix.expanded_candidates()

    configs: list[tuple[SweepCandidate, ExperimentConfig]] = []
    for cand in candidates:
        models = _merge_models(
            matrix.models,
            cand.models,
            registry=platform.models,
            project_id=matrix.project_id,
        )
        validate_models_config(
            models,
            check_env=True,
            strict_provider=(system.kind == "local"),
        )
        cfg = ExperimentConfig(
            system_id=matrix.system_id,
            dataset_id=dataset_id,
            top_k=cand.top_k if cand.top_k is not None else matrix.top_k,
            gold_span_overlap=matrix.gold_span_overlap,
            comparison_mode=(
                cand.comparison_mode
                if cand.comparison_mode is not None
                else matrix.comparison_mode
            ),
            retrieval_system_id=(
                cand.retrieval_system_id
                if cand.retrieval_system_id is not None
                else matrix.retrieval_system_id
            ),
            retrieval_mode=(
                cand.retrieval_mode
                if cand.retrieval_mode is not None
                else matrix.retrieval_mode
            ),
            reranker=cand.reranker if cand.reranker is not None else matrix.reranker,
            alpha=cand.alpha if cand.alpha is not None else matrix.alpha,
            min_rerank_score=(
                cand.min_rerank_score
                if cand.min_rerank_score is not None
                else matrix.min_rerank_score
            ),
            repetitions=cand.repetitions if cand.repetitions is not None else matrix.repetitions,
            models=models,
            dataset_checksum=dataset.checksum,
            git_sha=code_revision(),
            dataset_version=dataset.version,
            system_version=system.version,
        )
        configs.append((cand, cfg))

    if dry_run:
        previews: list[dict[str, Any]] = []
        est_total = 0.0
        for cand, cfg in configs:
            cached = (platform.store.run_dir(cfg.experiment_id) / "result.json").is_file()
            est_cost = 0.0 if cached else _estimate_candidate_cost(cfg, dataset.case_count)
            est_total += est_cost
            previews.append(
                {
                    "name": cand.name,
                    "experiment_id": cfg.experiment_id,
                    "already_cached": cached,
                    "estimated_cost_usd": est_cost,
                    "llm": cfg.models.llm.model,
                    "embedding": cfg.models.embedding.model,
                    "reranker": f"{cfg.reranker}:{cfg.models.reranker.model}",
                }
            )
        return {
            "dry_run": True,
            "system_id": matrix.system_id,
            "dataset_id": dataset_id,
            "case_count": dataset.case_count,
            "candidate_count": len(previews),
            "estimated_cost_usd": round(est_total, 6),
            "candidates": previews,
        }

    total_cost = 0.0
    reused_count = 0
    executed_count = 0
    stopped_by_budget = False
    completed_ids: list[str] = []
    rows: list[dict[str, Any]] = []

    for cand, cfg in configs:
        result_path = platform.store.run_dir(cfg.experiment_id) / "result.json"
        reused = False
        if result_path.is_file():
            existing = platform.store.get(cfg.experiment_id)
            if existing.status == "completed":
                reused = True
                result = existing
                reused_count += 1
        if not reused:
            if max_cost_usd > 0 and total_cost >= max_cost_usd:
                stopped_by_budget = True
                rows.append(
                    {
                        "name": cand.name,
                        "experiment_id": cfg.experiment_id,
                        "status": "skipped_budget",
                        "reused": False,
                    }
                )
                continue
            result, _ = platform.run_experiment(cfg)
            executed_count += 1
            total_cost += result.metrics.get("cost_total_usd", 0.0)

        if run_judge and cfg.models.effective_judges:
            existing_judge = platform.reports.get_judge(result.experiment_id)
            if existing_judge is None:
                platform.judge_experiment(result.experiment_id, project_id=matrix.project_id)

        completed_ids.append(result.experiment_id)
        card = platform.scorecard(result.experiment_id, project_id=matrix.project_id)
        m = card["metrics"]
        rows.append(
            {
                "name": cand.name,
                "experiment_id": result.experiment_id,
                "status": result.status,
                "reused": reused,
                "score": card["score"],
                "passed": card["passed"],
                "cost_per_query_usd": m.get("cost_per_query_usd", 0.0),
                "cost_total_usd": m.get("cost_total_usd", 0.0),
                "latency_p50_ms": m.get("latency_p50_ms", 0.0),
                "latency_p95_ms": m.get("latency_p95_ms", 0.0),
                "recall_at_k": m.get("recall_at_k", 0.0),
                "ndcg_at_k": m.get("ndcg_at_k", 0.0),
                "rerank_ndcg_gain": m.get("rerank_ndcg_gain"),
                "faithfulness": m.get("faithfulness", 0.0),
                "judge_metrics": card.get("judge", {}).get("metrics", {}),
            }
        )

    board = (
        platform.leaderboard(completed_ids, project_id=matrix.project_id)
        if completed_ids
        else {"entries": [], "pareto_frontier": []}
    )
    decision = (
        platform.decide(completed_ids, project_id=matrix.project_id)
        if completed_ids
        else {"decision": "no_eligible_candidate", "winner": None}
    )
    return {
        "dry_run": False,
        "system_id": matrix.system_id,
        "dataset_id": dataset_id,
        "candidates": rows,
        "leaderboard": board,
        "decision": decision,
        "total_cost_usd": round(total_cost, 6),
        "reused_count": reused_count,
        "executed_count": executed_count,
        "stopped_by_budget": stopped_by_budget,
    }
