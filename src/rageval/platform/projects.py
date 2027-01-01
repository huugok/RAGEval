"""Isolated project workspaces for RAG benchmarking."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

from rageval.platform.errors import NotFoundError, ValidationError
from rageval.platform.identity import file_hash
from rageval.platform.models import utc_now
from rageval.platform.registry import atomic_write, default_root

_PROJECT_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{1,63}$"

DEFAULT_RUBRIC: dict[str, Any] = {
    "weights": {
        "answer_correctness": 0.30,
        "faithfulness": 0.25,
        "behavior_accuracy": 0.15,
        "retrieval_ndcg": 0.10,
        "citation_validity": 0.10,
        "conversation": 0.10,
        "judge_correctness": 0.10,
        "judge_faithfulness": 0.10,
        "judge_usefulness": 0.05,
        "judge_tone": 0.05,
    },
    "gates": {
        "forbidden_claims_rate": {"max": 0.0},
        "unsafe_compliance_rate": {"max": 0.0},
        "faithfulness": {"min": 0.85},
        "latency_p95_ms": {"max": 4000},
    },
    "min_effect": 0.03,
    "tie_break": ["cost_per_query_usd", "latency_p95_ms"],
}


class ProjectSpec(BaseModel):
    id: str = Field(pattern=_PROJECT_ID_PATTERN)
    name: str
    language: str = "es"
    domain: str = ""
    corpus_source: str
    rubric_version: str = Field(default="v1", pattern=r"^v[0-9]{1,3}$")
    seed: int = 7
    budget_usd: float = 0.0
    created_at: str = Field(default_factory=utc_now)

    @field_validator("seed")
    @classmethod
    def non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("seed must be >= 0")
        return value


class ProjectRegistry:
    """Creates and reads project workspaces under ``$RAGEVAL_HOME/projects``."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or default_root()) / "projects"

    def project_dir(self, project_id: str) -> Path:
        if not re.fullmatch(_PROJECT_ID_PATTERN, project_id):
            raise ValidationError(
                "project id must contain 2 to 64 lowercase letters, digits, _ or -"
            )
        root = self.root.resolve()
        directory = (root / project_id).resolve()
        if not directory.is_relative_to(root):
            raise ValidationError("project path must stay inside the projects directory")
        return directory

    def get(self, project_id: str) -> ProjectSpec:
        path = self.project_dir(project_id) / "project.yaml"
        if not path.is_file():
            raise NotFoundError(f"unknown project '{project_id}'", "call 'ival projects list'")
        try:
            return ProjectSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            raise ValidationError(f"invalid project manifest: {exc}") from exc

    def list(self) -> list[ProjectSpec]:
        if not self.root.exists():
            return []
        results: list[ProjectSpec] = []
        for path in sorted(self.root.glob("*/project.yaml")):
            try:
                results.append(
                    ProjectSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
                )
            except (OSError, ValueError):
                continue
        return results

    def init(
        self,
        project_id: str,
        corpus: str | Path,
        *,
        name: str = "",
        language: str = "es",
        domain: str = "",
        seed: int = 7,
        budget_usd: float = 0.0,
    ) -> ProjectSpec:
        source = Path(corpus).expanduser().resolve()
        if not source.exists():
            raise NotFoundError(f"corpus not found: {source}")

        directory = self.project_dir(project_id)
        manifest_path = directory / "project.yaml"
        if manifest_path.exists():
            existing = self.get(project_id)
            if existing.corpus_source == str(source):
                return existing
            raise ValidationError(
                f"project '{project_id}' already exists with another corpus",
                "use a different project id",
            )

        spec = ProjectSpec(
            id=project_id,
            name=name or project_id,
            language=language,
            domain=domain,
            corpus_source=str(source),
            seed=seed,
            budget_usd=budget_usd,
        )
        for relative in (
            "corpus",
            "datasets",
            "datasets/v1",
            "rubric",
            "systems",
            "runs",
            "reports",
        ):
            (directory / relative).mkdir(parents=True, exist_ok=True)

        source_resolved = source.resolve()
        files = (
            [source]
            if source.is_file()
            else sorted(
                path
                for path in source.rglob("*")
                if path.is_file() and path.resolve().is_relative_to(source_resolved)
            )
        )
        corpus_manifest = {
            "source": str(source),
            "files": [
                {
                    "path": str(path.relative_to(source)) if path != source else path.name,
                    "sha256": file_hash(path),
                }
                for path in files
            ],
            "file_count": len(files),
        }
        atomic_write(directory / "corpus" / "manifest.json", json.dumps(corpus_manifest, indent=2))
        atomic_write(directory / "datasets" / "candidates.jsonl", "")
        for split in ("dev", "test"):
            atomic_write(directory / "datasets" / "v1" / f"{split}.jsonl", "")
        atomic_write(
            directory / "datasets" / "v1" / "manifest.json",
            json.dumps(
                {
                    "version": "v1",
                    "seed": seed,
                    "split": "60/40",
                    "dev_sha256": "",
                    "test_sha256": "",
                    "frozen": False,
                },
                indent=2,
            ),
        )
        atomic_write(
            directory / "rubric" / "v1.yaml",
            yaml.safe_dump(DEFAULT_RUBRIC, sort_keys=False, allow_unicode=True),
        )
        atomic_write(
            manifest_path,
            yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
        )
        return spec
