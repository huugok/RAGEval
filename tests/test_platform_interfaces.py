"""Tests for the agent-facing CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
    assert (
        main(
            [
                "systems",
                "register",
                "--id",
                "ref",
                "--name",
                "Reference",
                "--kind",
                "local",
                "--config-json",
                config,
            ]
        )
        == 0
    )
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
        [
            "systems",
            "register",
            "--id",
            "ref",
            "--name",
            "R",
            "--kind",
            "local",
            "--config-json",
            config,
        ]
    )
    main(["datasets", "register", DATASET, "--id", "gold"])
    capsys.readouterr()

    ids: list[str] = []
    for top_k in (3, 10):
        assert (
            main(
                [
                    "experiments",
                    "run",
                    "--system",
                    "ref",
                    "--dataset",
                    "gold",
                    "--top-k",
                    str(top_k),
                ]
            )
            == 0
        )
        ids.append(parse(capsys.readouterr().out)["experiment_id"])

    assert main(["compare", ids[0], ids[1]]) == 0
    comparison = parse(capsys.readouterr().out)
    assert comparison["baseline_id"] == ids[0]
    assert "precision_at_k" in comparison["deltas"]
