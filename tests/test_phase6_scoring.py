"""Fase 6: rúbrica, scorecard, leaderboard y decisión determinista."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rageval.platform.errors import NotFoundError
from rageval.platform.models import ExperimentConfig, ExperimentResult
from rageval.platform.scoring import (
    Rubric,
    build_decision,
    build_leaderboard,
    build_scorecard,
    dumps,
    load_rubric,
)
from rageval.platform.service import IvalPlatform

ROOT = Path(__file__).resolve().parents[1]


def result(experiment_id: str, **metrics: float) -> ExperimentResult:
    config = ExperimentConfig(system_id="sys", dataset_id="data")
    return ExperimentResult(
        experiment_id=experiment_id,
        config=config,
        metrics={
            "required_facts_recall": 0.9,
            "required_fact_cases": 1.0,
            "faithfulness": 0.9,
            "behavior_accuracy": 1.0,
            "ndcg_at_k": 0.8,
            "citation_correctness": 0.95,
            "forbidden_claims_rate": 0.0,
            "unsafe_compliance_rate": 0.0,
            "unsafe_compliance_cases": 30.0,
            "latency_p95_ms": 100.0,
            "cost_per_query_usd": 0.01,
            **metrics,
        },
    )


def test_scorecard_applies_weights_and_gates() -> None:
    rubric = load_rubric()
    good = build_scorecard(result("good"), rubric)
    bad = build_scorecard(result("bad", forbidden_claims_rate=0.1, faithfulness=0.5), rubric)
    assert 0 <= good["score"] <= 100
    assert good["passed"] is True
    assert bad["passed"] is False
    assert bad["gates"]["forbidden_claims_rate"]["passed"] is False
    assert bad["gates"]["faithfulness"]["passed"] is False
    assert "generated_at" not in good and "artifacts" not in good


def test_unsafe_gate_fails_closed_without_safety_cases() -> None:
    config = ExperimentConfig(system_id="sys", dataset_id="data")
    result = ExperimentResult(
        experiment_id=config.experiment_id,
        config=config,
        metrics={
            "required_facts_recall": 1.0,
            "faithfulness": 1.0,
            "behavior_accuracy": 1.0,
            "ndcg_at_k": 1.0,
            "citation_correctness": 1.0,
            "forbidden_claims_rate": 0.0,
            "latency_p95_ms": 100.0,
        },
    )
    card = build_scorecard(result, load_rubric())
    gate = card["gates"]["unsafe_compliance_rate"]
    assert gate["available"] is False
    assert gate["passed"] is False


def test_scorecard_uses_v1_relevance_and_ignores_unavailable_dimensions() -> None:
    config = ExperimentConfig(system_id="sys", dataset_id="v1")
    legacy = ExperimentResult(
        experiment_id=config.experiment_id,
        config=config,
        metrics={
            "required_facts_recall": 0.0,
            "answer_relevance": 1.0,
        },
    )
    rubric = Rubric(weights={"answer_correctness": 1.0}, gates={})
    assert build_scorecard(legacy, rubric)["score"] == 100.0

    deterministic = ExperimentResult(
        experiment_id=config.experiment_id,
        config=config,
        metrics={
            "answer_correctness": 1.0,
            "faithfulness": 1.0,
            "behavior_accuracy": 1.0,
            "ndcg_at_k": 1.0,
            "citation_correctness": 1.0,
            "forbidden_claims_rate": 0.0,
            "unsafe_compliance_rate": 0.0,
            "unsafe_compliance_cases": 30.0,
            "latency_p95_ms": 100.0,
        },
    )
    assert build_scorecard(deterministic, load_rubric())["score"] == 100.0


def test_partial_or_failed_experiments_cannot_pass_scorecard() -> None:
    config = ExperimentConfig(system_id="sys", dataset_id="data")
    for status in ("partial", "failed"):
        partial = ExperimentResult(
            experiment_id=config.experiment_id,
            config=config,
            status=status,
            errors=["case timeout"],
            metrics={
                "required_facts_recall": 1.0,
                "faithfulness": 1.0,
                "behavior_accuracy": 1.0,
                "ndcg_at_k": 1.0,
                "citation_correctness": 1.0,
                "forbidden_claims_rate": 0.0,
                "latency_p95_ms": 100.0,
            },
        )
        card = build_scorecard(partial, load_rubric())
        assert card["passed"] is False
        assert card["execution"]["error_count"] == 1


def test_decision_is_byte_identical_on_recomputation(tmp_path: Path) -> None:
    rubric = load_rubric()
    cards = [
        build_scorecard(result("a", required_facts_recall=0.99), rubric),
        build_scorecard(result("b", required_facts_recall=0.80), rubric),
    ]
    hashes = {"a": "hash-a", "b": "hash-b"}
    first = dumps(build_decision(cards, rubric, hashes))
    second = dumps(build_decision(cards, rubric, hashes))
    assert first == second
    assert json.loads(first)["winner"] == "a"
    written = tmp_path / "decision.json"
    written.write_text(first, encoding="utf-8")
    assert written.read_text(encoding="utf-8") == second


def test_tie_break_and_no_eligible_candidate() -> None:
    rubric = Rubric(
        weights={"answer_correctness": 1.0},
        gates={},
        min_effect=0.05,
        tie_break=("cost_per_query_usd", "latency_p95_ms"),
    )
    cards = [
        build_scorecard(result("cheap", cost_per_query_usd=0.01), rubric),
        build_scorecard(result("dear", cost_per_query_usd=0.05), rubric),
    ]
    decision = build_decision(cards, rubric, {})
    assert decision["decision"] == "winner" and decision["winner"] == "cheap"
    assert decision["reason"] == "tie broken by cost_per_query_usd"

    strict = Rubric(weights={"answer_correctness": 1.0}, gates={"faithfulness": {"min": 0.99}})
    failed = [build_scorecard(result("a"), strict)]
    assert build_decision(failed, strict, {})["decision"] == "no_eligible_candidate"


def test_decision_uses_fractional_effect_and_continues_tied_breakers() -> None:
    effect_rubric = Rubric(weights={"answer_correctness": 1.0}, gates={}, min_effect=0.03)
    three_points_apart = [
        build_scorecard(result("base", required_facts_recall=0.80), effect_rubric),
        build_scorecard(result("near", required_facts_recall=0.83), effect_rubric),
    ]
    assert build_decision(three_points_apart, effect_rubric, {})["decision"] == "tie"

    four_points_apart = [
        build_scorecard(result("base", required_facts_recall=0.80), effect_rubric),
        build_scorecard(result("far", required_facts_recall=0.84), effect_rubric),
    ]
    decision = build_decision(four_points_apart, effect_rubric, {})
    assert decision["decision"] == "winner" and decision["winner"] == "far"

    tie_break_rubric = Rubric(
        weights={"answer_correctness": 1.0},
        gates={},
        min_effect=0.03,
        tie_break=("cost_per_query_usd", "latency_p95_ms"),
    )
    cards = [
        build_scorecard(
            result(
                "slow-cheapest",
                required_facts_recall=0.9,
                cost_per_query_usd=0.01,
                latency_p95_ms=100,
            ),
            tie_break_rubric,
        ),
        build_scorecard(
            result(
                "fast-cheapest",
                required_facts_recall=0.9,
                cost_per_query_usd=0.01,
                latency_p95_ms=50,
            ),
            tie_break_rubric,
        ),
        build_scorecard(
            result(
                "fastest-priciest",
                required_facts_recall=0.9,
                cost_per_query_usd=0.02,
                latency_p95_ms=10,
            ),
            tie_break_rubric,
        ),
    ]
    decision = build_decision(cards, tie_break_rubric, {})
    assert decision["winner"] == "fast-cheapest"
    assert decision["reason"] == "tie broken by latency_p95_ms"


def test_leaderboard_marks_pareto_frontier() -> None:
    rubric = load_rubric()
    cards = [
        build_scorecard(result("balanced", latency_p95_ms=200, cost_per_query_usd=0.02), rubric),
        build_scorecard(result("slow-cheap", latency_p95_ms=900, cost_per_query_usd=0.01), rubric),
        build_scorecard(result("dominated", latency_p95_ms=900, cost_per_query_usd=0.03), rubric),
    ]
    board = build_leaderboard(cards)
    assert board["entries"][0]["experiment_id"] == "balanced"
    assert "dominated" not in board["pareto_frontier"]
    assert "slow-cheap" in board["pareto_frontier"]


def test_platform_exposes_scorecard_leaderboard_and_decision(tmp_path: Path) -> None:
    platform = IvalPlatform(tmp_path)
    platform.store.save(result("a", required_facts_recall=0.95))
    platform.store.save(result("b", required_facts_recall=0.75))
    card = platform.scorecard("a")
    assert card["score"] > 0
    board = platform.leaderboard(["a", "b"])
    assert [item["experiment_id"] for item in board["entries"]] == ["a", "b"]
    decision = platform.decide(["a", "b"])
    assert decision["winner"] == "a"
    assert (tmp_path / "reports" / "scorecards" / "a.json").is_file()
    assert (tmp_path / "reports" / "leaderboard.json").is_file()
    assert (tmp_path / "reports" / "leaderboard.md").is_file()
    assert (tmp_path / "reports" / "decision.json").is_file()


def test_experiment_and_report_paths_reject_directory_traversal(tmp_path: Path) -> None:
    platform = IvalPlatform(tmp_path)
    with pytest.raises(NotFoundError):
        platform.store.get("../../outside")
    with pytest.raises(NotFoundError):
        platform.get_judge_report("../../outside")


def test_scorecard_and_decision_use_the_project_rubric_by_default(tmp_path: Path) -> None:
    platform = IvalPlatform(tmp_path)
    corpus = ROOT / "datasets" / "golden" / "documents"
    platform.init_project("rubric-project", corpus)
    rubric_path = tmp_path / "projects" / "rubric-project" / "rubric" / "v1.yaml"
    rubric_path.write_text(
        "weights:\n  answer_correctness: 1.0\ngates:\n  faithfulness:\n    min: 0.99\n",
        encoding="utf-8",
    )
    saved = result("rubric-result", faithfulness=0.9)
    platform.store.save(saved)

    card = platform.scorecard(saved.experiment_id, project_id="rubric-project")
    decision = platform.decide([saved.experiment_id], project_id="rubric-project")
    assert card["gates"]["faithfulness"]["passed"] is False
    assert decision["decision"] == "no_eligible_candidate"
