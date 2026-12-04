"""Fase 7: judge pointwise, cache, executores, citas y calibración."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from rageval.api.v1 import create_v1_router
from rageval.evaluation.datasets import GoldenCase, GoldenDataset
from rageval.evaluation.judge import (
    CalibrationLabel,
    ClaudeCLIJudgeExecutor,
    JudgeService,
    JudgeVerdict,
    OpenAICompatibleJudgeExecutor,
    calibrate_report,
    cohen_kappa,
    evaluate_experiment,
)
from rageval.platform.models import (
    CaseResult,
    ExperimentConfig,
    ExperimentResult,
    ModelsConfig,
    ModelSpec,
    SystemSpec,
)
from rageval.platform.scoring import (
    ReportStore,
    Rubric,
    build_scorecard,
)
from rageval.platform.service import IvalPlatform

ROOT = Path(__file__).resolve().parents[1]
PASSAGE = "La póliza cubre daños por agua hasta 1000 EUR."
CASE = GoldenCase(
    id="case-1",
    query="¿Qué cubre por daños de agua?",
    relevant_sources=["policy.md"],
    reference_answer="La póliza cubre daños por agua hasta 1000 EUR.",
    gold_spans=(),
)


def spec(
    *,
    provider: str = "openai-compatible",
    model: str = "gpt-4o-mini",
    base_url: str = "http://judge.local/v1",
    family: str = "",
    prompt_template: str = "",
) -> ModelSpec:
    return ModelSpec(
        provider=provider,
        model=model,
        base_url=base_url,
        family=family,
        prompt_template=prompt_template,
    )


def verdict_payload(quote: str = PASSAGE, score: int = 2) -> str:
    dimension = {
        "score": score,
        "justification": "El pasaje respalda la evaluación.",
        "evidence_quote": quote,
    }
    return json.dumps(
        {name: dimension for name in ("correctness", "faithfulness", "usefulness", "tone")}
    )


class FakeExecutor:
    def __init__(self, content: str | None = None) -> None:
        self.content = content or verdict_payload()
        self.calls: list[str] = []

    def complete(self, prompt: str) -> str:
        self.calls.append(prompt)
        return self.content


def test_model_config_versions_the_judge_and_prompt() -> None:
    first = ModelsConfig(
        judge=spec(),
    )
    second = ModelsConfig(
        judge=spec(model="gpt-4.1-mini"),
    )
    prompt = ModelsConfig(
        judge=spec(prompt_template="Judge this JSON: {{INPUT_JSON}}"),
    )
    assert first.judge_hash
    assert first.judge_hash != second.judge_hash
    assert first.judge_hash != prompt.judge_hash
    assert (
        ExperimentConfig(
            system_id="system",
            dataset_id="dataset",
            models=first,
        ).experiment_id
        != ExperimentConfig(
            system_id="system",
            dataset_id="dataset",
            models=second,
        ).experiment_id
    )
    with pytest.raises(ValidationError):
        ModelsConfig(judge=ModelSpec(provider="unsupported", model="model"))
    with pytest.raises(ValidationError):
        ModelsConfig(
            judge=ModelSpec(
                provider="claude-cli",
                model="claude-sonnet-4-5",
                api_key_env="ANTHROPIC_API_KEY",
            )
        )
    with pytest.raises(ValidationError):
        ModelsConfig(judge=spec(prompt_template="No input slot"))
    with pytest.raises(ValidationError):
        ModelsConfig(judge=spec().model_copy(update={"parameters": {"temperature": 0.2}}))


def test_pointwise_judge_cites_passage_and_caches_verdict(tmp_path: Path) -> None:
    executor = FakeExecutor(f"```json\n{verdict_payload()}\n```")
    models = ModelsConfig(judge=spec())
    service = JudgeService(tmp_path, models.judge, models.judge_hash, executor=executor)
    passages = [{"chunk_id": "chunk-1", "document_id": "policy", "text": PASSAGE}]

    first = service.judge(CASE, "Hasta 1000 EUR. [chunk-1]", passages)
    second = service.judge(CASE, "Hasta 1000 EUR. [chunk-1]", passages)

    assert isinstance(first, JudgeVerdict)
    assert first == second
    assert len(executor.calls) == 1
    assert "do not compare candidates" in executor.calls[0]
    assert "gpt-4o" not in executor.calls[0]
    assert "Hasta 1000 EUR." in executor.calls[0]
    changed = service.judge(
        CASE,
        "Hasta 1000 EUR. [chunk-1]",
        [
            {
                "chunk_id": "chunk-1",
                "document_id": "policy",
                "text": PASSAGE + " Otra cláusula.",
            }
        ],
    )
    assert changed is not None
    assert len(executor.calls) == 2
    assert service.judge(CASE, "Hasta 1000 EUR.", []) is None


def test_judge_rejects_quotes_not_found_in_evidence(tmp_path: Path) -> None:
    executor = FakeExecutor(verdict_payload("una cita inventada"))
    models = ModelsConfig(judge=spec())
    service = JudgeService(tmp_path, models.judge, models.judge_hash, executor=executor)
    with pytest.raises(ValueError, match="must match a supplied passage"):
        service.judge(CASE, "answer", [{"chunk_id": "c1", "text": PASSAGE}])
    assert not list((tmp_path / "cache" / "judge").glob("*.json"))


def test_judge_retries_transient_transport_failures(tmp_path: Path) -> None:
    class RetryExecutor(FakeExecutor):
        def complete(self, prompt: str) -> str:
            if not self.calls:
                self.calls.append(prompt)
                request = httpx.Request("POST", "http://judge.local")
                raise httpx.ConnectError("temporary network error", request=request)
            return super().complete(prompt)

    executor = RetryExecutor()
    models = ModelsConfig(judge=spec().model_copy(update={"retries": 1}))
    service = JudgeService(tmp_path, models.judge, models.judge_hash, executor=executor)
    verdict = service.judge(CASE, "answer", [{"chunk_id": "c1", "text": PASSAGE}])
    assert verdict is not None
    assert service.retry_count == 1
    assert len(executor.calls) == 2


def test_openai_compatible_executor_uses_json_mode_and_env_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("Authorization")
        seen["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": verdict_payload()}}]},
        )

    monkeypatch.setenv("RAGEVAL_JUDGE_KEY", "secret-value")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    executor = OpenAICompatibleJudgeExecutor(
        ModelSpec(
            provider="openai-compatible",
            model="judge-model",
            base_url="http://judge.local/v1",
            api_key_env="RAGEVAL_JUDGE_KEY",
        ),
        client=client,
    )
    assert executor.complete("prompt") == verdict_payload()
    assert seen["auth"] == "Bearer secret-value"
    assert seen["payload"]["temperature"] == 0
    assert seen["payload"]["response_format"] == {"type": "json_object"}
    assert seen["payload"]["messages"][1]["content"] == "prompt"


def test_claude_cli_uses_subscription_and_removes_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-be-passed")
    captured: dict[str, Any] = {}

    class Completed:
        returncode = 0
        stdout = json.dumps({"type": "result", "result": verdict_payload()})
        stderr = ""

    def fake_run(command: list[str], **kwargs: Any) -> Completed:
        captured["command"] = command
        captured["input"] = kwargs["input"]
        captured["env"] = kwargs["env"]
        return Completed()

    executor = ClaudeCLIJudgeExecutor(
        ModelSpec(provider="claude-cli", model="claude-sonnet-4-5"),
        run=fake_run,
    )
    assert executor.complete("evaluate") == verdict_payload()
    assert captured["command"][:4] == ["claude", "-p", "--output-format", "json"]
    assert captured["input"] == "evaluate"
    assert "ANTHROPIC_API_KEY" not in captured["env"]
    with pytest.raises(ValueError, match="not API credentials"):
        ClaudeCLIJudgeExecutor(
            ModelSpec(
                provider="claude-cli",
                model="claude-sonnet-4-5",
                api_key_env="ANTHROPIC_API_KEY",
            )
        )


def test_cohen_kappa_and_calibration_threshold() -> None:
    assert cohen_kappa([0, 1, 2, 0], [0, 1, 2, 0]) == 1.0
    assert cohen_kappa([0, 0, 2, 2], [2, 2, 0, 0]) == -1.0
    verdicts: list[dict[str, Any]] = []
    labels: list[CalibrationLabel] = []
    for index in range(30):
        score = 0 if index < 15 else 2
        verdict = {
            "case_id": f"case-{index}",
            "repetition": 0,
            **{
                dimension: {"score": score, "justification": "x", "evidence_quote": PASSAGE}
                for dimension in ("correctness", "faithfulness", "usefulness", "tone")
            },
        }
        verdicts.append(verdict)
        labels.append(
            CalibrationLabel(
                case_id=f"case-{index}",
                correctness=score,
                faithfulness=score,
                usefulness=score,
                tone=score,
            )
        )
    report = {"verdicts": verdicts, "reliability": {"status": "uncalibrated"}}
    calibrated = calibrate_report(report, labels)
    assert calibrated["reliability"]["reliable"] is True
    assert calibrated["reliability"]["cohen_kappa"] == 1.0
    with pytest.raises(ValueError, match="at least 30"):
        calibrate_report(report, labels[:29])

    for index, verdict in enumerate(verdicts):
        verdict["correctness"]["score"] = 2 if index < 15 else 0
    unreliable = calibrate_report(report, labels)
    assert unreliable["reliability"]["reliable"] is False
    assert unreliable["reliability"]["status"] == "unreliable"

    for index, verdict in enumerate(verdicts):
        verdict["correctness"]["score"] = 0 if index < 8 else 2
    mixed = calibrate_report(report, labels)
    assert mixed["reliability"]["cohen_kappa"] > 0.6
    assert mixed["reliability"]["by_dimension"]["correctness"] < 0.6
    assert mixed["reliability"]["reliable"] is False


def test_experiment_judging_reports_family_warning_and_normalized_metrics(
    tmp_path: Path,
) -> None:
    candidate = ModelSpec(
        provider="openai-compatible",
        model="gpt-4o",
        base_url="http://candidate.local/v1",
    )
    judge = spec(model="gpt-4o-mini")
    models = ModelsConfig(llm=candidate, judge=judge)
    config = ExperimentConfig(system_id="system", dataset_id="dataset", models=models)
    result = ExperimentResult(
        experiment_id=config.experiment_id,
        config=config,
        cases=[
            CaseResult(
                case_id=CASE.id,
                query=CASE.query,
                answer_text="La póliza cubre daños por agua.",
                evidence=[{"chunk_id": "chunk-1", "document_id": "policy", "text": PASSAGE}],
            )
        ],
    )
    dataset = GoldenDataset(cases=(CASE,))
    report = evaluate_experiment(tmp_path, result, dataset, executor=FakeExecutor())
    assert report["judged_count"] == 1
    assert report["metrics"]["judge_correctness"] == 1.0
    assert report["reliability"]["status"] == "uncalibrated"
    assert report["warnings"] and "gpt" in report["warnings"][0]


def test_experiment_retains_passages_only_when_a_judge_is_configured(
    tmp_path: Path,
) -> None:
    platform = IvalPlatform(tmp_path)
    platform.register_system(
        SystemSpec(
            id="judge-local",
            name="Local",
            kind="local",
            config={
                "source_dir": str(ROOT / "datasets" / "golden" / "documents"),
                "storage_backend": "memory",
            },
        )
    )
    platform.register_dataset(
        ROOT / "datasets" / "golden" / "queries.jsonl",
        dataset_id="judge-golden",
    )
    baseline, _ = platform.run_experiment(
        ExperimentConfig(system_id="judge-local", dataset_id="judge-golden", top_k=3)
    )
    with_judge, _ = platform.run_experiment(
        ExperimentConfig(
            system_id="judge-local",
            dataset_id="judge-golden",
            top_k=3,
            models=ModelsConfig(judge=spec()),
        )
    )
    assert baseline.cases and all(not case.evidence for case in baseline.cases)
    assert with_judge.cases and any(case.evidence for case in with_judge.cases)


def test_unreliable_judge_metrics_do_not_affect_scorecard(tmp_path: Path) -> None:
    config = ExperimentConfig(system_id="system", dataset_id="dataset")
    result = ExperimentResult(
        experiment_id=config.experiment_id,
        config=config,
        metrics={"required_facts_recall": 0.8, "required_fact_cases": 1.0},
    )
    rubric = Rubric(
        weights={"answer_correctness": 1.0, "judge_correctness": 1.0},
        gates={},
    )
    judge_report = {
        "metrics": {"judge_correctness": 1.0},
        "reliability": {
            "status": "unreliable",
            "reliable": False,
            "cohen_kappa": 0.4,
            "by_dimension": {},
            "label_count": 30,
        },
        "warnings": [],
        "judged_count": 30,
    }
    card = build_scorecard(result, rubric, judge_report)
    assert card["score"] == 80.0
    assert card["judge"]["status"] == "unreliable"
    assert card["judge"]["reliable"] is False


def test_judge_artifacts_and_project_calibration_are_persisted(tmp_path: Path) -> None:
    platform = IvalPlatform(tmp_path)
    platform.init_project("judge-project", ROOT / "datasets" / "golden" / "documents")
    reports = ReportStore(tmp_path)
    report = {
        "experiment_id": "exp-123",
        "judge_hash": "judge-hash",
        "metrics": {"judge_correctness": 0.8},
        "reliability": {"status": "uncalibrated", "reliable": False},
    }
    reports.save_judge(report)
    reports.save_judge_calibration(
        "judge-project",
        "judge-hash",
        {"reliability": {"status": "reliable", "reliable": True}},
    )
    assert reports.get_judge("exp-123") == report
    assert reports.get_judge_calibration("judge-project", "judge-hash") == {
        "reliability": {"status": "reliable", "reliable": True}
    }


def test_platform_calibration_unlocks_project_judge_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    platform = IvalPlatform(tmp_path)
    platform.init_project("judge-project", ROOT / "datasets" / "golden" / "documents")
    cases = tuple(
        GoldenCase(
            id=f"case-{index}",
            query=f"Question {index}",
            relevant_sources=["policy.md"],
        )
        for index in range(30)
    )
    dataset_path = tmp_path / "calibration-cases.jsonl"
    dataset_path.write_text(
        "".join(case.model_dump_json() + "\n" for case in cases),
        encoding="utf-8",
    )
    platform.register_dataset(dataset_path, dataset_id="calibration")
    models = ModelsConfig(judge=spec())
    config = ExperimentConfig(
        system_id="system",
        dataset_id="calibration",
        models=models,
    )
    result = ExperimentResult(
        experiment_id=config.experiment_id,
        config=config,
        cases=[
            CaseResult(
                case_id=case.id,
                query=case.query,
                answer_text="An evaluated response",
                evidence=[{"chunk_id": "c1", "text": PASSAGE}],
            )
            for case in cases
        ],
        metrics={"required_facts_recall": 0.8},
    )
    platform.store.save(result)
    score = {
        "score": 2,
        "justification": "Supported by the retrieved passage.",
        "evidence_quote": PASSAGE,
    }
    judge_report = {
        "experiment_id": result.experiment_id,
        "judge_hash": config.models.judge_hash,
        "metrics": {
            "judge_correctness": 1.0,
            "judge_faithfulness": 1.0,
            "judge_usefulness": 1.0,
            "judge_tone": 1.0,
        },
        "reliability": {
            "status": "uncalibrated",
            "reliable": False,
            "cohen_kappa": None,
            "by_dimension": {},
            "label_count": 0,
        },
        "warnings": [],
        "judged_count": 30,
        "verdicts": [
            {
                "case_id": case.id,
                "repetition": 0,
                **{
                    dimension: score
                    for dimension in ("correctness", "faithfulness", "usefulness", "tone")
                },
            }
            for case in cases
        ],
    }
    monkeypatch.setattr(
        "rageval.platform.service.evaluate_experiment",
        lambda *args, **kwargs: judge_report,
    )
    labels_path = tmp_path / "human-labels.jsonl"
    labels_path.write_text(
        "".join(
            CalibrationLabel(
                case_id=case.id,
                correctness=2,
                faithfulness=2,
                usefulness=2,
                tone=2,
            ).model_dump_json()
            + "\n"
            for case in cases
        ),
        encoding="utf-8",
    )

    calibration = platform.calibrate_judge(result.experiment_id, "judge-project", labels_path)
    rubric_path = tmp_path / "judge-rubric.yaml"
    rubric_path.write_text(
        "weights:\n  judge_correctness: 1.0\ngates: {}\n",
        encoding="utf-8",
    )
    card = platform.scorecard(
        result.experiment_id,
        rubric_path=str(rubric_path),
        project_id="judge-project",
    )
    assert calibration["reliability"]["reliable"] is True
    assert calibration["reliability"]["labels_hash"]
    assert card["judge"]["status"] == "reliable"
    assert card["score"] == 100.0
    platform.init_project("other-project", ROOT / "datasets" / "golden" / "documents")
    other_card = platform.scorecard(
        result.experiment_id,
        rubric_path=str(rubric_path),
        project_id="other-project",
    )
    assert other_card["judge"]["status"] == "uncalibrated"
    assert other_card["score"] == 0.0


def test_http_judge_endpoint_and_cli_command_are_machine_friendly(
    tmp_path: Path,
) -> None:
    from rageval.ival_cli import build_parser

    args = build_parser().parse_args(["judge", "run", "experiment-1", "--project", "project-1"])
    assert (args.group, args.action, args.experiment_id, args.project) == (
        "judge",
        "run",
        "experiment-1",
        "project-1",
    )

    platform = IvalPlatform(tmp_path)
    platform.judge_experiment = lambda experiment_id, project_id="": {
        "experiment_id": experiment_id,
        "project_id": project_id,
        "judged_count": 1,
    }
    platform.get_judge_report = lambda experiment_id: {
        "experiment_id": experiment_id,
        "judged_count": 1,
    }
    app = FastAPI()
    app.include_router(create_v1_router(platform))

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/v1/judge/experiment-1",
                json={"project_id": "project-1"},
            )
            assert response.status_code == 200
            assert response.json() == {
                "experiment_id": "experiment-1",
                "project_id": "project-1",
                "judged_count": 1,
            }
            stored = await client.get("/v1/experiments/experiment-1/judge")
            assert stored.status_code == 200
            assert stored.json() == {
                "experiment_id": "experiment-1",
                "judged_count": 1,
            }

    asyncio.run(scenario())
