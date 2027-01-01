"""Fase 5: crear, validar, revisar y congelar datasets por proyecto."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rageval.evaluation import GoldenCase, GoldSpan
from rageval.platform.errors import ValidationError
from rageval.platform.service import IvalPlatform

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "datasets" / "golden" / "documents"


def project(tmp_path: Path) -> IvalPlatform:
    platform = IvalPlatform(tmp_path)
    platform.init_project("support-acme", CORPUS, language="es", seed=7)
    platform.ingest_corpus("support-acme")
    return platform


def candidates(tmp_path: Path) -> Path:
    return tmp_path / "projects" / "support-acme" / "datasets" / "candidates.jsonl"


def load(path: Path) -> list[GoldenCase]:
    return [
        GoldenCase.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_synthesize_is_stratified_deterministic_and_dry_runnable(tmp_path: Path) -> None:
    platform = project(tmp_path)
    summary = platform.synthesize_dataset(
        "support-acme", 20, seed=7, dry_run=True, max_cost_usd=1.0
    )
    assert summary["cases"] == 20 and summary["dry_run"] is True
    assert summary["calls"] == 0 and summary["cost_usd"] == 0.0
    assert candidates(tmp_path).read_text(encoding="utf-8") == ""
    assert len(summary["by_type"]) == 10

    first = platform.synthesize_dataset("support-acme", 20, seed=7)
    content = candidates(tmp_path).read_bytes()
    assert first["cases"] == 20
    assert platform.synthesize_dataset("support-acme", 20, seed=7) == first
    assert candidates(tmp_path).read_bytes() == content
    cases = load(candidates(tmp_path))
    assert {case.id for case in cases} == {f"c{i:04d}" for i in range(20)}
    assert all(case.review.status == "pending" for case in cases)
    assert all(case.gold_spans or case.expected_behavior != "answer" for case in cases)


def test_validation_reports_issues_and_fills_gold_text(tmp_path: Path) -> None:
    platform = project(tmp_path)
    platform.synthesize_dataset("support-acme", 20, seed=7)
    report = platform.validate_dataset("support-acme")
    assert report["cases"] == 20
    assert report["accepted"] + report["rejected"] == 20
    assert isinstance(report["issues"], dict)
    assert all(span.text for case in load(candidates(tmp_path)) for span in case.gold_spans)
    assert (tmp_path / "projects" / "support-acme" / "datasets" / "validation.json").is_file()

    path = candidates(tmp_path)
    cases = load(path)
    cases[0].gold_spans = (GoldSpan(document_id="policy", start=0, end=999999),)
    cases[0].reference_answer = "afirmación sin respaldo"
    path.write_text("".join(case.model_dump_json() + "\n" for case in cases), encoding="utf-8")
    broken = platform.validate_dataset("support-acme")
    assert broken["issues"]["c0000"]
    assert load(path)[0].review.status == "rejected"


def test_review_freeze_and_coverage(tmp_path: Path) -> None:
    platform = project(tmp_path)
    platform.synthesize_dataset("support-acme", 20, seed=7)
    platform.validate_dataset("support-acme")
    pending = platform.review_dataset("support-acme")
    assert pending["pending"]

    with pytest.raises(ValidationError):
        platform.freeze_dataset("support-acme")

    decisions = [
        {"id": case.id, "status": "accepted", "by": "hugo", "at": "2026-12-02"}
        for case in load(candidates(tmp_path))
    ]
    reviewed = platform.review_dataset("support-acme", decisions)
    assert reviewed["reviewed"] == len(decisions)
    assert reviewed["by_status"]["accepted"] == 20

    manifest = platform.freeze_dataset("support-acme", seed=7)
    assert manifest["frozen"] is True
    assert manifest["dev_count"] + manifest["test_count"] == 20
    assert manifest["dev_count"] > 0 and manifest["test_count"] > 0
    assert manifest["dev_sha256"] and manifest["test_sha256"]
    assert platform.freeze_dataset("support-acme", seed=7) == manifest
    directory = tmp_path / "projects" / "support-acme" / "datasets" / "v1"
    dev = load(directory / "dev.jsonl")
    test = load(directory / "test.jsonl")
    assert not {case.id for case in dev} & {case.id for case in test}
    coverage = platform.dataset_coverage("support-acme")
    assert coverage["cases"] == 20 and coverage["document_count"] >= 1
    assert coverage["by_type"] and coverage["unanswerable_ratio"] >= 0.0

    with pytest.raises(ValidationError):
        platform.synthesize_dataset("support-acme", 5)


def test_freeze_keeps_test_nonempty_when_every_stratum_is_a_singleton(
    tmp_path: Path,
) -> None:
    platform = project(tmp_path)
    platform.synthesize_dataset("support-acme", 10, seed=7)
    cases = load(candidates(tmp_path))
    platform.review_dataset(
        "support-acme",
        [{"id": case.id, "status": "accepted"} for case in cases],
    )
    manifest = platform.freeze_dataset("support-acme", seed=7)
    assert manifest["dev_count"] > 0
    assert manifest["test_count"] > 0


def test_validate_accepts_a_single_file_corpus(tmp_path: Path) -> None:
    corpus_file = tmp_path / "policy.md"
    corpus_file.write_text(
        "La póliza cubre daños por agua hasta 1000 EUR para cada siniestro.",
        encoding="utf-8",
    )
    platform = IvalPlatform(tmp_path / "home")
    platform.init_project("single-file", corpus_file, seed=3)
    platform.synthesize_dataset("single-file", 1, seed=3)
    result = platform.validate_dataset("single-file")
    assert result["rejected"] == 0


def test_import_logs_anonymizes_and_deduplicates(tmp_path: Path) -> None:
    platform = project(tmp_path)
    logs = tmp_path / "logs.jsonl"
    logs.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "query": (
                            "Ana Pérez DNI 12345678Z, ana@example.com, 612 345 678, "
                            "IBAN ES9121000418450200051332"
                        )
                    }
                ),
                json.dumps({"text": "Consulta sobre la póliza"}),
                json.dumps(
                    {
                        "query": (
                            "Ana Pérez DNI 12345678Z, ana@example.com, 612 345 678, "
                            "IBAN ES9121000418450200051332"
                        )
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    result = platform.import_logs("support-acme", logs)
    assert result["imported"] == 2 and result["total"] == 2
    imported = [case for case in load(candidates(tmp_path)) if case.origin == "imported"]
    assert "<email>" in imported[0].query and "<phone>" in imported[0].query
    assert "<id>" in imported[0].query and "<iban>" in imported[0].query
    assert "12345678Z" not in imported[0].query
    assert "ES9121000418450200051332" not in imported[0].query
    assert all(case.review.status == "pending" for case in imported)


def test_cli_exposes_dataset_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from rageval.ival_cli import main

    monkeypatch.setenv("RAGEVAL_HOME", str(tmp_path))
    monkeypatch.setenv("RAG_LOG_LEVEL", "ERROR")
    assert main(["projects", "init", "cli-proj", "--corpus", str(CORPUS)]) == 0
    capsys.readouterr()
    assert main(["datasets", "synthesize", "cli-proj", "--n", "5", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["cases"] == 5
