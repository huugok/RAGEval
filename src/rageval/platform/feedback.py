"""Prioritized feedback assembly for coding agents."""

from __future__ import annotations

from rageval.platform.diagnostics import analyze
from rageval.platform.models import ExperimentResult, FeedbackReport, Finding

_SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


def prioritize(findings: list[Finding]) -> list[Finding]:
    return sorted(
        findings,
        key=lambda finding: (
            _SEVERITY_ORDER[finding.severity],
            min((action.priority for action in finding.recommended_actions), default=5),
            finding.code,
        ),
    )


def build_feedback(result: ExperimentResult) -> FeedbackReport:
    findings = prioritize(analyze(result))
    if not findings:
        return FeedbackReport(
            experiment_id=result.experiment_id,
            summary="All measured quality targets met; no corrective actions required.",
            findings=[],
            next_steps=["Commit the experiment artifact as a baseline for future comparisons."],
        )

    next_steps: list[str] = []
    for finding in findings:
        for action in finding.recommended_actions:
            if action.priority <= 2 and action.action_id not in next_steps:
                next_steps.append(f"[{finding.code}] {action.description}")
            if len(next_steps) >= 6:
                break
        if len(next_steps) >= 6:
            break
    return FeedbackReport(
        experiment_id=result.experiment_id,
        summary=(
            f"{len(findings)} finding(s): "
            + ", ".join(f"{finding.code}({finding.severity})" for finding in findings[:5])
        ),
        findings=findings,
        next_steps=next_steps,
    )
