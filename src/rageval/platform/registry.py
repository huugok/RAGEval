"""Filesystem registries and immutable experiment artifacts."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, cast

from rageval.evaluation.datasets import GoldenDataset
from rageval.platform.errors import ExperimentError, NotFoundError, ValidationError
from rageval.platform.models import (
    DatasetSpec,
    ExperimentResult,
    FeedbackReport,
    SystemSpec,
    digest,
)


def default_root() -> Path:
    return Path(os.environ.get("RAGEVAL_HOME", "./.rageval")).expanduser().resolve()


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"cannot read registry file {path}: {exc}") from exc


class SystemRegistry:
    """Stores typed system specs; never stores credentials."""

    def __init__(self, root: Path | None = None) -> None:
        self.path = (root or default_root()) / "systems.json"

    def _payload(self) -> dict[str, Any]:
        return read_json(self.path)

    def register(self, spec: SystemSpec) -> SystemSpec:
        payload = self._payload()
        systems = payload.setdefault("systems", {})
        if spec.id in systems:
            raise ValidationError(
                f"system '{spec.id}' already exists", "use another id or remove it first"
            )
        systems[spec.id] = spec.model_dump(mode="json")
        atomic_write(self.path, json.dumps(payload, indent=2, ensure_ascii=False))
        return spec

    def get(self, system_id: str) -> SystemSpec:
        systems = self._payload().get("systems", {})
        if system_id not in systems:
            raise NotFoundError(
                f"unknown system '{system_id}'", "call 'ival systems list' to see registered ids"
            )
        return SystemSpec.model_validate(systems[system_id])

    def list(self) -> list[SystemSpec]:
        return [
            SystemSpec.model_validate(item)
            for item in self._payload().get("systems", {}).values()
        ]

    def remove(self, system_id: str) -> None:
        payload = self._payload()
        systems = payload.get("systems", {})
        if system_id not in systems:
            raise NotFoundError(f"unknown system '{system_id}'")
        del systems[system_id]
        atomic_write(self.path, json.dumps(payload, indent=2, ensure_ascii=False))


class DatasetRegistry:
    """Validates and registers datasets by content checksum."""

    def __init__(self, root: Path | None = None) -> None:
        self.path = (root or default_root()) / "datasets.json"

    def _payload(self) -> dict[str, Any]:
        return read_json(self.path)

    def register(
        self,
        path: str | Path,
        *,
        dataset_id: str,
        name: str = "",
        version: str = "1.0",
        description: str = "",
        corpus: str | Path | None = None,
    ) -> DatasetSpec:
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise NotFoundError(f"dataset file not found: {source}")
        corpus_source = ""
        if corpus:
            corpus_path = Path(corpus).expanduser().resolve()
            if not corpus_path.exists():
                raise NotFoundError(f"corpus not found: {corpus_path}")
            corpus_source = str(corpus_path)
        content = source.read_text(encoding="utf-8")
        try:
            dataset = GoldenDataset.load(source)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        spec = DatasetSpec(
            id=dataset_id,
            name=name or source.stem,
            version=version,
            path=str(source),
            checksum=digest(content),
            case_count=len(dataset.cases),
            description=description,
            corpus_source=corpus_source,
            intents=tuple(sorted({case.query.split()[0] for case in dataset.cases})),
        )
        payload = self._payload()
        datasets = payload.setdefault("datasets", {})
        if spec.id in datasets:
            raise ValidationError(f"dataset '{spec.id}' already exists")
        datasets[spec.id] = spec.model_dump(mode="json")
        atomic_write(self.path, json.dumps(payload, indent=2, ensure_ascii=False))
        return spec

    def get(self, dataset_id: str) -> DatasetSpec:
        datasets = self._payload().get("datasets", {})
        if dataset_id not in datasets:
            raise NotFoundError(
                f"unknown dataset '{dataset_id}'", "call 'ival datasets list' to see registered ids"
            )
        return DatasetSpec.model_validate(datasets[dataset_id])

    def list(self) -> list[DatasetSpec]:
        return [
            DatasetSpec.model_validate(item)
            for item in self._payload().get("datasets", {}).values()
        ]

    def load_cases(self, dataset_id: str) -> GoldenDataset:
        spec = self.get(dataset_id)
        return GoldenDataset.load(spec.path)


class ExperimentStore:
    """Persists result, trace and feedback artifacts for every experiment."""

    def __init__(self, root: Path | None = None) -> None:
        self.runs_dir = (root or default_root()) / "runs"

    def run_dir(self, experiment_id: str) -> Path:
        root = self.runs_dir.resolve()
        directory = (root / experiment_id).resolve()
        if not directory.is_relative_to(root):
            raise NotFoundError(f"unknown experiment '{experiment_id}'")
        return directory

    def save(
        self,
        result: ExperimentResult,
        feedback: FeedbackReport | None = None,
        trace: list[dict[str, Any]] | None = None,
    ) -> dict[str, str]:
        directory = self.run_dir(result.experiment_id)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        if directory.exists():
            if not (directory / "result.json").is_file():
                raise ExperimentError(
                    f"incomplete artifact directory for {result.experiment_id}",
                    "move the incomplete directory aside before retrying",
                )
            existing = self.get(result.experiment_id)
            if existing.config != result.config:
                raise ExperimentError(
                    f"experiment id collision for {result.experiment_id}",
                    "include model identities and dataset hash in the configuration",
                )
            required = {"result", "trace"}
            if not required <= existing.artifacts.keys():
                raise ExperimentError(
                    f"incomplete artifacts for {result.experiment_id}",
                    "move the incomplete run directory aside before retrying",
                )
            result.artifacts = existing.artifacts
            return result.artifacts
        staging = Path(
            tempfile.mkdtemp(
                dir=self.runs_dir,
                prefix=f".{result.experiment_id}.tmp-",
            )
        )
        files = {
            "result": str(directory / "result.json"),
            "trace": str(directory / "trace.jsonl"),
        }
        try:
            atomic_write(
                staging / "trace.jsonl",
                "".join(
                    json.dumps(item, ensure_ascii=False) + "\n"
                    for item in (trace or [])
                ),
            )
            if feedback is not None:
                files["feedback"] = str(directory / "feedback.json")
                atomic_write(staging / "feedback.json", feedback.model_dump_json(indent=2))
            result.artifacts = files
            atomic_write(staging / "result.json", result.model_dump_json(indent=2))
            try:
                os.rename(staging, directory)
            except OSError as exc:
                if not directory.is_dir():
                    raise
                existing = self.get(result.experiment_id)
                if existing.config != result.config:
                    raise ExperimentError(
                        f"experiment id collision for {result.experiment_id}",
                        "include model identities and dataset hash in the configuration",
                    ) from exc
                if not {"result", "trace"} <= existing.artifacts.keys():
                    raise ExperimentError(
                        f"incomplete artifacts for {result.experiment_id}",
                        "inspect the existing run directory before retrying",
                    ) from exc
                result.artifacts = existing.artifacts
                return result.artifacts
            return files
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    def get(self, experiment_id: str) -> ExperimentResult:
        path = self.run_dir(experiment_id) / "result.json"
        if not path.exists():
            raise NotFoundError(f"unknown experiment '{experiment_id}'")
        try:
            return ExperimentResult.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValidationError(f"invalid experiment artifact: {exc}") from exc

    def get_feedback(self, experiment_id: str) -> FeedbackReport:
        path = self.run_dir(experiment_id) / "feedback.json"
        if not path.exists():
            raise NotFoundError(f"no feedback for experiment '{experiment_id}'")
        return FeedbackReport.model_validate_json(path.read_text(encoding="utf-8"))

    def list(self) -> list[dict[str, Any]]:
        if not self.runs_dir.exists():
            return []
        results: list[dict[str, Any]] = []
        for path in sorted(self.runs_dir.glob("*/result.json")):
            if path.parent.name.startswith("."):
                continue
            try:
                result = ExperimentResult.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            results.append(
                {
                    "experiment_id": result.experiment_id,
                    "system_id": result.config.system_id,
                    "dataset_id": result.config.dataset_id,
                    "status": result.status,
                    "generated_at": result.generated_at,
                    "metrics": result.metrics,
                }
            )
        return results
