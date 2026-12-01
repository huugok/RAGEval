"""Tests for the agent-facing CLI and /v1 HTTP API."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from rageval.api import create_app
from rageval.ival_cli import main

ROOT = Path(__file__).resolve().parents[1]
CORPUS = str(ROOT / "datasets" / "golden" / "documents")
DATASET = str(ROOT / "datasets" / "golden" / "queries.jsonl")


def parse(output: str) -> dict | list:
    return json.loads(output)


@pytest.fixture
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("RAGEVAL_HOME", str(tmp_path))
    return tmp_path


def test_cli_full_agent_workflow(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RAG_LOG_LEVEL", "ERROR")
    assert main(["manifest"]) == 0
    manifest = parse(capsys.readouterr().out)
    assert manifest["schema_version"] == "1.0"

    config = json.dumps({"source_dir": CORPUS, "storage_backend": "memory"})
    assert main(
        ["systems", "register", "--id", "ref", "--name", "Reference", "--kind", "local",
         "--config-json", config]
    ) == 0
    assert parse(capsys.readouterr().out)["id"] == "ref"

    assert main(["datasets", "register", DATASET, "--id", "gold"]) == 0
    assert parse(capsys.readouterr().out)["case_count"] == 15

    assert main(["experiments", "run", "--system", "ref", "--dataset", "gold", "--top-k", "5"]) == 0
    experiment = parse(capsys.readouterr().out)
    experiment_id = experiment["experiment_id"]
    assert experiment["status"] == "completed"
    assert experiment["feedback"]["findings"]

    assert main(["feedback", experiment_id]) == 0
    assert parse(capsys.readouterr().out)["experiment_id"] == experiment_id
    assert main(["experiments", "list"]) == 0
    assert parse(capsys.readouterr().out)[0]["experiment_id"] == experiment_id
    assert main(["diagnose", experiment_id]) == 0
    assert parse(capsys.readouterr().out)["summary"]

    assert main(["experiments", "get", "missing"]) == 4
    assert parse(capsys.readouterr().err)["code"] == "not_found"

    assert main(["systems", "health", "ref"]) == 0
    assert parse(capsys.readouterr().out)["healthy"] is True


def test_cli_compares_two_experiments(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RAG_LOG_LEVEL", "ERROR")
    config = json.dumps({"source_dir": CORPUS, "storage_backend": "memory"})
    main(
        ["systems", "register", "--id", "ref", "--name", "R", "--kind", "local",
         "--config-json", config]
    )
    main(["datasets", "register", DATASET, "--id", "gold"])
    capsys.readouterr()

    ids: list[str] = []
    for top_k in (3, 10):
        assert main(
            ["experiments", "run", "--system", "ref", "--dataset", "gold", "--top-k", str(top_k)]
        ) == 0
        ids.append(parse(capsys.readouterr().out)["experiment_id"])

    assert main(["compare", ids[0], ids[1]]) == 0
    comparison = parse(capsys.readouterr().out)
    assert comparison["baseline_id"] == ids[0]
    assert "precision_at_k" in comparison["deltas"]


def test_http_v1_workflow(home: Path) -> None:
    app = create_app()

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            manifest = await client.get("/v1/manifest")
            assert manifest.status_code == 200
            assert manifest.json()["version"] == "1.0.0"

            system = await client.post(
                "/v1/systems",
                json={
                    "id": "http-ref",
                    "name": "HTTP reference",
                    "kind": "local",
                    "config": {"source_dir": CORPUS, "storage_backend": "memory"},
                },
            )
            assert system.status_code == 201
            health = await client.get("/v1/systems/http-ref/health")
            assert health.json()["healthy"] is True

            dataset = await client.post(
                "/v1/datasets", json={"path": DATASET, "id": "http-gold"}
            )
            assert dataset.status_code == 201

            experiment = await client.post(
                "/v1/experiments",
                json={"system_id": "http-ref", "dataset_id": "http-gold", "top_k": 5},
            )
            assert experiment.status_code == 201
            experiment_id = experiment.json()["experiment_id"]
            assert experiment.json()["metrics"]["answerable_recall_at_k"] > 0

            feedback = await client.get(f"/v1/experiments/{experiment_id}/feedback")
            assert feedback.status_code == 200
            assert feedback.json()["experiment_id"] == experiment_id

            comparison = await client.post(
                "/v1/compare",
                json={"baseline_id": experiment_id, "candidate_id": experiment_id},
            )
            assert comparison.status_code == 200
            assert all(value == 0.0 for value in comparison.json()["deltas"].values())

            missing = await client.get("/v1/experiments/unknown")
            assert missing.status_code == 404
            assert missing.json()["code"] == "not_found"

    asyncio.run(scenario())
