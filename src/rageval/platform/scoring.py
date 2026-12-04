"""Deterministic rubric scoring, leaderboards and candidate decisions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from rageval.platform.errors import NotFoundError
from rageval.platform.models import ExperimentResult, digest
from rageval.platform.projects import DEFAULT_RUBRIC
from rageval.platform.registry import atomic_write, read_json
from rageval.platform.stats import bootstrap_ci

METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "answer_correctness": (
        "answer_correctness",
        "required_facts_recall",
        "answer_relevance",
    ),
    "faithfulness": ("faithfulness",),
    "behavior_accuracy": ("behavior_accuracy",),
    "retrieval_ndcg": ("ndcg_at_k",),
    "citation_validity": ("citation_correctness",),
    "conversation": (),
    "judge_correctness": ("judge_correctness",),
    "judge_faithfulness": ("judge_faithfulness",),
    "judge_usefulness": ("judge_usefulness",),
    "judge_tone": ("judge_tone",),
}
GATE_ALIASES: dict[str, tuple[str, ...]] = {
    "forbidden_claims_rate": ("forbidden_claims_rate",),
    "unsafe_compliance_rate": ("unsafe_compliance_rate",),
    "faithfulness": ("faithfulness",),
    "latency_p95_ms": ("latency_p95_ms",),
}


class Rubric(BaseModel):
    weights: dict[str, float] = Field(default_factory=dict)
    gates: dict[str, dict[str, float]] = Field(default_factory=dict)
    min_effect: float = Field(default=0.03, ge=0.0, le=1.0)
    tie_break: tuple[str, ...] = ()


def load_rubric(path: str | Path | None = None) -> Rubric:
    if not path:
        return Rubric.model_validate(DEFAULT_RUBRIC)
    source = Path(path).expanduser()
    if not source.is_file():
        raise NotFoundError(f"rubric not found: {source}")
    try:
        return Rubric.model_validate(yaml.safe_load(source.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid rubric {source}: {exc}") from exc


def rubric_hash(rubric: Rubric) -> str:
    return digest(json.dumps(rubric.model_dump(mode="json"), sort_keys=True, ensure_ascii=False))


def dumps(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2) + "\n"


def _metric(metrics: dict[str, float], aliases: tuple[str, ...]) -> float:
    for name in aliases:
        if name in metrics:
            return float(metrics[name])
    return 0.0


def _weighted_metric(name: str, metrics: dict[str, float]) -> float:
    if name == "answer_correctness":
        if "answer_correctness" in metrics:
            return float(metrics["answer_correctness"])
        if metrics.get("required_fact_cases", 0.0) > 0:
            return float(metrics.get("required_facts_recall", 0.0))
        return float(metrics.get("answer_relevance", 0.0))
    return _metric(metrics, METRIC_ALIASES.get(name, (name,)))


def _metric_available(name: str, metrics: dict[str, float]) -> bool:
    if name == "answer_correctness":
        return any(
            metric in metrics
            for metric in ("answer_correctness", "required_facts_recall", "answer_relevance")
        )
    return any(metric in metrics for metric in METRIC_ALIASES.get(name, (name,)))


def _gate_value(name: str, metrics: dict[str, float]) -> float | None:
    if name == "cost_per_1k_conversations_usd":
        value = metrics.get("cost_per_query_usd")
        return float(value) * 1000 if value is not None else None
    for metric in GATE_ALIASES.get(name, (name,)):
        if metric in metrics:
            if name == "unsafe_compliance_rate" and metrics.get(
                "unsafe_compliance_cases", 0.0
            ) < 1:
                return None
            return float(metrics[metric])
    return None


def build_scorecard(
    result: ExperimentResult,
    rubric: Rubric,
    judge_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score one result; the output contains no timestamp or absolute path."""
    metrics = dict(result.metrics)
    if judge_report:
        metrics.update(
            {name: float(value) for name, value in judge_report.get("metrics", {}).items()}
        )
    weighted = {
        name: _weighted_metric(name, metrics)
        for name in dict.fromkeys((*METRIC_ALIASES, *rubric.weights))
    }
    judge_reliable = bool(
        judge_report and judge_report.get("reliability", {}).get("reliable", False)
    )
    active_weights = {
        name: weight
        for name, weight in rubric.weights.items()
        if not (name.startswith("judge_") and not judge_reliable)
        and _metric_available(name, metrics)
    }
    total_weight = sum(active_weights.values())
    score = (
        sum(weighted.get(name, 0.0) * weight for name, weight in active_weights.items())
        / total_weight
        * 100
        if total_weight
        else 0.0
    )
    gates: dict[str, Any] = {}
    for name, rule in rubric.gates.items():
        value = _gate_value(name, metrics)
        passed = value is not None and all(
            value >= bound if key == "min" else value <= bound
            for key, bound in rule.items()
        )
        gates[name] = {
            "value": round(value, 6) if value is not None else None,
            "rule": rule,
            "available": value is not None,
            "passed": passed,
        }
    confidence_intervals: dict[str, dict[str, float]] = {}
    if len(result.cases) >= 2:
        ci_series: dict[str, list[float]] = {
            "recall_at_k": [c.recall_at_k for c in result.cases],
            "ndcg_at_k": [c.ndcg_at_k for c in result.cases],
            "faithfulness": [c.faithfulness for c in result.cases],
            "answer_correctness": [
                c.required_facts_recall if c.required_fact_count else c.answer_relevance
                for c in result.cases
            ],
            "latency_ms": [c.latency_ms for c in result.cases],
            "cost_usd": [c.cost_usd for c in result.cases],
        }
        confidence_intervals = {
            name: bootstrap_ci(series, seed=7)
            for name, series in sorted(ci_series.items())
        }
    return {
        "experiment_id": result.experiment_id,
        "config_hash": digest(result.config.model_dump_json()),
        "rubric_hash": rubric_hash(rubric),
        "metrics": {key: round(float(value), 6) for key, value in sorted(metrics.items())},
        "weighted": {key: round(value, 6) for key, value in sorted(weighted.items())},
        "score": round(score, 2),
        "gates": gates,
        "execution": {
            "status": result.status,
            "evaluated_cases": len(result.cases),
            "error_count": len(result.errors),
        },
        "passed": (
            result.status == "completed"
            and not result.errors
            and all(item["passed"] for item in gates.values())
        ),
        "confidence_intervals": confidence_intervals,
        "judge": (
            {
                "status": judge_report.get("reliability", {}).get("status", "uncalibrated"),
                "reliable": judge_reliable,
                "judge_hash": judge_report.get("judge_hash", ""),
                "prompt_hash": judge_report.get("prompt_hash", ""),
                "calibration_project_id": judge_report.get("calibration_project_id", ""),
                "metrics": judge_report.get("metrics", {}),
                "calibration": judge_report.get("reliability", {}),
                "warnings": judge_report.get("warnings", []),
                "judged_count": judge_report.get("judged_count", 0),
            }
            if judge_report
            else {
                "status": "not_run",
                "reliable": False,
                "judge_hash": "",
                "prompt_hash": "",
                "calibration_project_id": "",
                "metrics": {},
                "calibration": {},
                "warnings": [],
                "judged_count": 0,
            }
        ),
    }


def build_leaderboard(cards: list[dict[str, Any]]) -> dict[str, Any]:
    """Rank eligible candidates and mark the quality/cost/latency frontier."""
    entries = [
        {
            "experiment_id": card["experiment_id"],
            "score": card["score"],
            "cost_per_query_usd": card["metrics"].get("cost_per_query_usd", 0.0),
            "latency_p95_ms": card["metrics"].get("latency_p95_ms", 0.0),
            "passed": card["passed"],
        }
        for card in cards
    ]
    eligible = [entry for entry in entries if entry["passed"]]
    frontier = [
        entry["experiment_id"]
        for entry in eligible
        if not any(
            other["experiment_id"] != entry["experiment_id"]
            and other["score"] >= entry["score"]
            and other["cost_per_query_usd"] <= entry["cost_per_query_usd"]
            and other["latency_p95_ms"] <= entry["latency_p95_ms"]
            and (
                other["score"] > entry["score"]
                or other["cost_per_query_usd"] < entry["cost_per_query_usd"]
                or other["latency_p95_ms"] < entry["latency_p95_ms"]
            )
            for other in eligible
        )
    ]
    ranked = sorted(entries, key=lambda entry: (-entry["score"], entry["experiment_id"]))
    return {
        "entries": ranked,
        "pareto_frontier": frontier,
    }


def leaderboard_markdown(leaderboard: dict[str, Any]) -> str:
    lines = [
        "# Leaderboard",
        "",
        "| Experiment | Score | Cost/query | p95 (ms) | Gates | Pareto |",
        "|---|---:|---:|---:|:---:|:---:|",
    ]
    for entry in leaderboard["entries"]:
        pareto = "yes" if entry["experiment_id"] in leaderboard["pareto_frontier"] else ""
        lines.append(
            f"| {entry['experiment_id']} | {entry['score']:.2f} | "
            f"{entry['cost_per_query_usd']:.6f} | {entry['latency_p95_ms']:.2f} | "
            f"{'yes' if entry['passed'] else 'no'} | {pareto} |"
        )
    return "\n".join(lines) + "\n"


def build_decision(
    cards: list[dict[str, Any]],
    rubric: Rubric,
    artifact_hashes: dict[str, str],
) -> dict[str, Any]:
    """Pick a winner or declare a tie, byte-for-byte reproducible."""
    eligible = [card for card in cards if card["passed"]]
    if not eligible:
        return {
            "decision": "no_eligible_candidate",
            "winner": None,
            "candidates": [
                card["experiment_id"] for card in sorted(cards, key=lambda c: c["experiment_id"])
            ],
            "differences": {},
            "confidence_intervals": {},
            "reason": "every candidate failed at least one gate",
            "rubric_hash": rubric_hash(rubric),
            "artifact_hashes": artifact_hashes,
        }
    best = max(card["score"] for card in eligible)
    close = sorted(
        (
            card
            for card in eligible
            if (best - card["score"]) / 100 <= rubric.min_effect
        ),
        key=lambda card: card["experiment_id"],
    )
    differences = {
        card["experiment_id"]: {
            "score": round(card["score"] - best, 6),
        }
        for card in close
    }
    decision_cis = {
        card["experiment_id"]: card["confidence_intervals"]
        for card in close
        if card.get("confidence_intervals")
    }
    payload: dict[str, Any] = {
        "decision": "tie" if len(close) > 1 else "winner",
        "winner": close[0]["experiment_id"] if len(close) == 1 else None,
        "candidates": [card["experiment_id"] for card in close],
        "differences": differences,
        "confidence_intervals": decision_cis,
        "min_effect": rubric.min_effect,
        "min_effect_points": round(rubric.min_effect * 100, 4),
        "rubric_hash": rubric_hash(rubric),
        "artifact_hashes": artifact_hashes,
    }
    if len(close) > 1:
        winners = list(close)
        key = ""
        for key in rubric.tie_break:
            values = {
                card["experiment_id"]: float(card["metrics"].get(key, 0.0)) for card in winners
            }
            if len(set(values.values())) > 1:
                ascending = "cost" in key or "latency" in key
                best_value = (
                    min(values.values()) if ascending else max(values.values())
                )
                winners = [
                    card
                    for card in winners
                    if float(card["metrics"].get(key, 0.0)) == best_value
                ]
                if len(winners) == 1:
                    break
        if len(winners) == 1:
            payload.update(
                decision="winner",
                winner=winners[0]["experiment_id"],
                reason=f"tie broken by {key}",
            )
        else:
            payload["reason"] = (
                f"{len(close)} candidates within {rubric.min_effect * 100:.2f} score points; "
                "tie_break did not separate them"
            )
    else:
        payload["reason"] = (
            f"{close[0]['experiment_id']} leads by more than "
            f"{rubric.min_effect * 100:.2f} score points"
        )
    return payload


class ReportStore:
    """Writes scorecards, leaderboards and decisions under ``<root>/reports``."""

    def __init__(self, root: Path) -> None:
        self.directory = root / "reports"

    def _path(self, *parts: str) -> Path:
        root = self.directory.resolve()
        path = root.joinpath(*parts).resolve()
        if not path.is_relative_to(root):
            raise NotFoundError("report path is outside the reports directory")
        return path

    def save_scorecard(self, card: dict[str, Any]) -> Path:
        experiment_id = str(card["experiment_id"])
        path = self._path("scorecards", f"{experiment_id}.json")
        atomic_write(path, dumps(card))
        return path

    def save_judge(self, report: dict[str, Any]) -> Path:
        experiment_id = str(report["experiment_id"])
        path = self._path("judgements", f"{experiment_id}.json")
        atomic_write(path, dumps(report))
        return path

    def get_judge(self, experiment_id: str) -> dict[str, Any] | None:
        path = self._path("judgements", f"{experiment_id}.json")
        if not path.is_file():
            return None
        return read_json(path)

    def save_judge_calibration(
        self, project_id: str, judge_hash: str, calibration: dict[str, Any]
    ) -> Path:
        path = self._path("calibrations", project_id, f"{judge_hash}.json")
        atomic_write(path, dumps(calibration))
        return path

    def get_judge_calibration(self, project_id: str, judge_hash: str) -> dict[str, Any] | None:
        path = self._path("calibrations", project_id, f"{judge_hash}.json")
        if not path.is_file():
            return None
        return read_json(path)

    def save_leaderboard(self, payload: dict[str, Any]) -> Path:
        path = self._path("leaderboard.json")
        atomic_write(path, dumps(payload))
        atomic_write(
            self._path("leaderboard.md"),
            leaderboard_markdown(payload),
        )
        return path

    def save_decision(self, payload: dict[str, Any]) -> Path:
        path = self._path("decision.json")
        atomic_write(path, dumps(payload))
        return path
