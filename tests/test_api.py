"""Tests for the HTTP API and CLI."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from rageval.api import create_app
from rageval.cli import main
from rageval.config import Settings, get_settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def settings() -> Settings:
    return Settings(storage_backend="memory", log_json=False)


def test_health_and_query_endpoints(settings: Settings) -> None:
    app = create_app(settings)

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/health")
            assert response.status_code == 200
            assert response.json()["status"] == "ok"

            invalid = await client.post("/query", json={"query": "  "})
            assert invalid.status_code == 422

            ingest = await client.post(
                "/ingest",
                json={"source_dir": str(ROOT / "datasets" / "golden" / "documents")},
            )
            assert ingest.status_code == 200
            job_id = ingest.json()["job_id"]
            for _ in range(30):
                status = await client.get(f"/ingest/{job_id}")
                if status.json()["status"] in {"completed", "failed"}:
                    break
                await asyncio.sleep(0.01)
            assert status.json()["status"] == "completed"

            documents = await client.get("/documents")
            assert len(documents.json()) == 6

            answer = await client.post("/query", json={"query": "¿Cuál es el límite de comida?"})
            assert answer.status_code == 200
            payload = answer.json()
            assert payload["abstained"] is False
            assert payload["citations"] and "25 EUR" in payload["text"]

            missing = await client.get("/ingest/does-not-exist")
            assert missing.status_code == 404

    asyncio.run(scenario())


def test_evaluate_endpoint(settings: Settings) -> None:
    app = create_app(settings)

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/evaluate", json={"top_k": 5})
            assert response.status_code == 200
            assert response.json()["aggregates"]["abstention_accuracy"] >= 0.9
            invalid = await client.post("/evaluate", json={"dataset": "/missing.jsonl"})
            assert invalid.status_code == 400

    asyncio.run(scenario())


def test_cli_query_and_evaluate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setenv("RAG_STORAGE_BACKEND", "json")
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_LOG_LEVEL", "ERROR")
    get_settings.cache_clear()
    corpus = str(ROOT / "datasets" / "golden" / "documents")
    assert main(["ingest", corpus]) == 0
    capsys.readouterr()
    assert main(["query", "¿Cuánto dura el periodo de prueba?", "--json"]) == 0
    import json

    payload = json.loads(capsys.readouterr().out)
    assert payload["abstained"] is False

    assert (
        main(
            [
                "benchmark",
                "--dataset",
                str(ROOT / "datasets" / "golden" / "queries.jsonl"),
                "--corpus",
                str(ROOT / "datasets" / "golden" / "documents"),
            ]
        )
        == 0
    )
    assert "hybrid" in capsys.readouterr().out
