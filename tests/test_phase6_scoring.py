"""Fase 6: rúbrica, scorecard, leaderboard y decisión determinista."""

from __future__ import annotations

import json
from pathlib import Path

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


def result(experiment_id: str, **metrics: float) -> ExperimentResult:
    config = ExperimentConfig(system_id="sys", dataset_id="data")
    return ExperimentResult(
        experiment_id=experiment_id,
        config=config,
        metrics={
            "required_facts_recall": 0.9,
            "faithfulness": 0.9,
            "behavior_accuracy": 1.0,
            "ndcg_at_k": 0.8,
            "citation_correctness": 0.95,
            "forbidden_claims_rate": 0.0,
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
