"""Tests for experiment execution, diagnostics, comparison and the facade."""

from __future__ import annotations

from pathlib import Path

from rageval.platform import build_feedback
from rageval.platform.diagnostics import analyze
from rageval.platform.models import (
    CaseResult,
    ExperimentConfig,
    ExperimentResult,
    FeedbackReport,
    SystemSpec,
)
from rageval.platform.service import IvalPlatform as Platform

ROOT = Path(__file__).resolve().parents[1]


def seeded_platform(tmp_path: Path) -> Platform:
    platform = Platform(tmp_path)
    platform.register_system(
        SystemSpec(
            id="local-under-test",
            name="Local",
            kind="local",
            config={
                "source_dir": str(ROOT / "datasets" / "golden" / "documents"),
                "storage_backend": "memory",
            },
        )
    )
    platform.register_dataset(ROOT / "datasets" / "golden" / "queries.jsonl", dataset_id="golden")
    return platform


def manifest_fields(platform: Platform) -> None:
    manifest = platform.manifest()
    assert manifest["schema_version"] == "1.0"
    assert manifest["interfaces"] == ["cli"]
    assert any("ival experiments run" in item for item in manifest["workflow"])
    assert manifest["exit_codes"]["success"] == 0


def test_manifest_is_machine_friendly(tmp_path: Path) -> None:
    manifest_fields(Platform(tmp_path))


def test_experiment_runs_and_persists_everything(tmp_path: Path) -> None:
    platform = seeded_platform(tmp_path)
    config = ExperimentConfig(
        system_id="local-under-test", dataset_id="golden", top_k=5, repetitions=1
    )
    result, feedback = platform.run_experiment(config)
    assert len(result.cases) == 15
    assert result.status == "completed"
    assert result.metrics["answerable_recall_at_k"] > 0
    assert Path(result.artifacts["result"]).is_file()
    assert Path(result.artifacts["trace"]).read_text().count("retrieve") >= 15
    assert Path(result.artifacts["feedback"]).is_file()
    assert isinstance(feedback, FeedbackReport)
    assert platform.get_experiment(result.experiment_id).experiment_id == result.experiment_id
    assert platform.get_feedback(result.experiment_id) == feedback
    assert platform.list_experiments()[0]["experiment_id"] == result.experiment_id
    assert platform.health("local-under-test")["healthy"] is True


def test_same_config_is_reproducible(tmp_path: Path) -> None:
    platform = seeded_platform(tmp_path)
    config = ExperimentConfig(system_id="local-under-test", dataset_id="golden", top_k=5)
    first, _ = platform.run_experiment(config)
    second, _ = platform.run_experiment(config)
    assert first.experiment_id == second.experiment_id
    assert [case.model_dump(exclude={"latency_ms"}) for case in first.cases] == [
        case.model_dump(exclude={"latency_ms"}) for case in second.cases
    ]


def test_compare_detects_regressions_and_improvements(tmp_path: Path) -> None:
    platform = seeded_platform(tmp_path)
    baseline, _ = platform.run_experiment(
        ExperimentConfig(system_id="local-under-test", dataset_id="golden", top_k=3)
    )
    candidate, _ = platform.run_experiment(
        ExperimentConfig(system_id="local-under-test", dataset_id="golden", top_k=10)
    )
    result = platform.compare(baseline.experiment_id, candidate.experiment_id)
    assert result.deltas
    assert result.improvements or result.regressions
    assert "precision_at_k" in result.deltas


def test_diagnostics_rules_use_measured_evidence() -> None:
    config = ExperimentConfig(system_id="s", dataset_id="d", top_k=3)
    bad_case = CaseResult(
        case_id="q1",
        query="q",
        intent="detail",
        recall_at_k=0.0,
        mrr=0.0,
        faithfulness=0.2,
        abstention_correct=False,
        citation_correctness=0.1,
        latency_ms=800.0,
        cost_usd=0.05,
    )
    result = ExperimentResult(
        experiment_id=config.experiment_id,
        config=config,
        metrics={
            "answerable_recall_at_k": 0.1,
            "recall_at_k": 0.1,
            "mrr": 0.0,
            "faithfulness": 0.2,
            "abstention_accuracy": 0.0,
            "citation_correctness": 0.1,
            "latency_p95_ms": 800.0,
            "cost_per_query_usd": 0.05,
        },
        cases=[bad_case],
        errors=["q2: timeout"],
    )
    findings = analyze(result)
    codes = {finding.code for finding in findings}
    assert {
        "low_recall",
        "low_faithfulness",
        "abstention_mismatch",
        "citation_mismatch",
        "high_latency",
        "high_cost",
        "execution_errors",
    } <= codes
    assert all(finding.recommended_actions for finding in findings)
    assert any(
        action.config_path == "top_k"
        for finding in findings
        for action in finding.recommended_actions
    )
    feedback = build_feedback(result)
    assert feedback.findings and feedback.next_steps
    assert feedback.findings[0].severity in {"critical", "high"}


def test_diagnostics_clean_result_has_no_findings() -> None:
    config = ExperimentConfig(system_id="s", dataset_id="d")
    result = ExperimentResult(
        experiment_id=config.experiment_id,
        config=config,
        metrics={
            "answerable_recall_at_k": 1.0,
            "mrr": 0.95,
            "faithfulness": 0.95,
            "abstention_accuracy": 1.0,
            "citation_correctness": 1.0,
            "latency_p95_ms": 20.0,
            "cost_per_query_usd": 0.0,
        },
    )
    assert analyze(result) == []
    assert build_feedback(result).summary.startswith("All measured")
