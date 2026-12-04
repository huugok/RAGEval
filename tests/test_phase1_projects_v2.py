"""Fase 1: case format v2, migration and isolated projects."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from rageval.evaluation import GoldenCase, GoldenDataset, GoldSpan, Turn
from rageval.platform.dataset_factory import DatasetFactory
from rageval.platform.errors import NotFoundError
from rageval.platform.errors import ValidationError as PlatformValidationError
from rageval.platform.projects import ProjectRegistry, ProjectSpec
from rageval.platform.service import IvalPlatform

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "datasets" / "golden" / "queries.jsonl"
CORPUS = ROOT / "datasets" / "golden" / "documents"


def test_v2_case_validates_turns_spans_and_behaviour() -> None:
    case = GoldenCase(
        id="c0042",
        query="¿Y por incendio?",
        relevant_sources=["policy.md"],
        turns=(
            Turn(role="user", content="¿Cuánto cubre por agua?"),
            Turn(role="assistant", content="Hasta 1000 EUR."),
            Turn(role="user", content="¿Y por incendio?"),
        ),
        gold_spans=(GoldSpan(document_id="policy", start=812, end=870),),
        reference_answer="Hasta 5000 EUR.",
        required_facts=(),
        expected_behavior="answer",
        forbidden_claims=("1000 EUR por incendio",),
        origin="synthetic",
    )
    assert case.is_v2
    assert len(case.turns) == 3
    assert case.expected_behavior == "answer"
    with pytest.raises(ValidationError):
        GoldSpan(document_id="policy", start=10, end=10)
    with pytest.raises(ValidationError):
        GoldenCase(id="bad", query="q", turns=(Turn(role="user", content="q"),))
    converted = GoldenCase(id="negative", query="q", relevant_sources=["a.md"], answerable=False)
    assert converted.expected_behavior == "abstain"


def test_migration_keeps_every_case_and_v1_still_loads(tmp_path: Path) -> None:
    v1 = GoldenDataset.load(GOLDEN)
    v2 = v1.migrate_to_v2()
    assert v1.version == "1.0" and v2.version == "2.0"
    assert len(v1.cases) == len(v2.cases) == 15
    assert {case.id for case in v1.cases} == {case.id for case in v2.cases}
    assert all(case.turns and case.expected_behavior for case in v2.cases)
    assert all(case.relevant_sources or case.relevant_keywords for case in v2.cases)
    assert GoldenDataset.load(GOLDEN).cases[0].turns == ()

    output = v2.save_jsonl(tmp_path / "v2.jsonl")
    loaded = GoldenDataset.load(output)
    assert len(loaded.cases) == 15 and loaded.cases[0].is_v2


def test_cli_migrates_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from rageval.ival_cli import main

    monkeypatch.setenv("RAGEVAL_HOME", str(tmp_path))
    monkeypatch.setenv("RAG_LOG_LEVEL", "ERROR")
    output = tmp_path / "migrated.jsonl"
    assert main(["datasets", "migrate", "--input", str(GOLDEN), "--output", str(output)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["cases"] == 15 and payload["version"] == "2.0"
    assert GoldenDataset.load(output).cases[0].is_v2


def test_project_init_creates_workspace_and_is_idempotent(tmp_path: Path) -> None:
    registry = ProjectRegistry(tmp_path)
    spec = registry.init(
        "support-acme",
        CORPUS,
        name="Soporte ACME",
        language="es",
        domain="seguros",
        seed=7,
        budget_usd=10.0,
    )
    directory = registry.project_dir("support-acme")
    expected = [
        "project.yaml",
        "corpus/manifest.json",
        "datasets/candidates.jsonl",
        "datasets/v1/dev.jsonl",
        "datasets/v1/test.jsonl",
        "datasets/v1/manifest.json",
        "rubric/v1.yaml",
        "systems",
        "runs",
        "reports",
    ]
    for relative in expected:
        assert (directory / relative).exists(), relative

    manifest = json.loads((directory / "corpus" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["file_count"] >= 6
    assert all(entry["sha256"] for entry in manifest["files"])
    rubric = yaml.safe_load((directory / "rubric" / "v1.yaml").read_text(encoding="utf-8"))
    assert rubric["gates"]["forbidden_claims_rate"]["max"] == 0.0

    assert registry.get("support-acme") == spec
    assert [item.id for item in registry.list()] == ["support-acme"]
    assert registry.init("support-acme", CORPUS) == spec
    with pytest.raises(PlatformValidationError):
        registry.init("support-acme", GOLDEN)


def test_project_ids_cannot_escape_or_create_missing_workspaces(tmp_path: Path) -> None:
    root = tmp_path / "home"
    registry = ProjectRegistry(root)
    factory = DatasetFactory(registry)

    with pytest.raises(PlatformValidationError):
        registry.get("../../escape")
    with pytest.raises(NotFoundError):
        factory.review("missing-project", decisions=[])

    escaped = tmp_path / "escape" / "datasets" / "candidates.jsonl"
    assert not escaped.exists()
    with pytest.raises(ValidationError):
        ProjectSpec(
            id="rubric-project",
            name="Bad rubric path",
            corpus_source=str(CORPUS),
            rubric_version="../../outside",
        )


def test_platform_and_cli_expose_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from rageval.ival_cli import main

    platform = IvalPlatform(tmp_path)
    spec = platform.init_project("proj", CORPUS, language="es")
    assert spec["id"] == "proj"
    assert platform.list_projects()[0]["id"] == "proj"

    monkeypatch.setenv("RAGEVAL_HOME", str(tmp_path))
    monkeypatch.setenv("RAG_LOG_LEVEL", "ERROR")
    assert main(["projects", "list"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["id"] == "proj"
