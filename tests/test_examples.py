"""Tests verifying that shipped examples stay valid and runnable."""

from __future__ import annotations

import threading
from pathlib import Path

import httpx
from examples.http_adapter.mock_rag_server import make_server

from rageval.platform.model_profiles import ModelRegistry


def test_mock_http_rag_server_contract() -> None:
    server = make_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(base_url=base, timeout=5.0) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok"}

            retrieved = client.post("/retrieve", json={"query": "daños por agua", "top_k": 2})
            assert retrieved.status_code == 200
            results = retrieved.json()["results"]
            assert len(results) == 2
            assert results[0]["chunk_id"] == "policy-water-01"

            generated = client.post(
                "/generate",
                json={"query": "daños por agua", "evidence": results[:1]},
            )
            assert generated.status_code == 200
            payload = generated.json()
            assert payload["abstained"] is False
            assert payload["citations"] == ["policy-water-01"]
            assert "usage" in payload
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_models_example_yaml_parses_with_check_env_false(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "ival")
    registered = reg.register_file(Path("examples/models.example.yaml"), check_env=False)
    ids = {profile.id for profile in registered}
    assert {"local-hashing-384", "local-extractive", "openai-gpt4o-mini"} <= ids
