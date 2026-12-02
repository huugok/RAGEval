"""Fase 13: rerankers cross-encoder local y HTTP genérico."""

from __future__ import annotations

import json
import sys
from types import ModuleType
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from rageval.config import Settings
from rageval.domain import Chunk, SearchHit
from rageval.platform.adapters import LocalSystemAdapter
from rageval.platform.models import ExperimentConfig, ModelsConfig, ModelSpec, SystemSpec
from rageval.reranking.providers import (
    CrossEncoderReranker,
    HttpReranker,
    make_reranker,
)


def hits() -> list[SearchHit]:
    return [
        SearchHit(
            chunk=Chunk(id="a", document_id="d", text="daños por agua", ordinal=0), score=0.9
        ),
        SearchHit(chunk=Chunk(id="b", document_id="d", text="sin relación", ordinal=1), score=0.8),
    ]


class FakeCrossEncoder:
    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def predict(self, pairs: Any) -> list[float]:
        self.pairs = list(pairs)
        return [3.0, -3.0]


def test_cross_encoder_scores_pairs_locally() -> None:
    model = FakeCrossEncoder()
    reranker = CrossEncoderReranker(model=model)
    ranked = reranker.rerank("daños", hits(), top_n=2)
    assert reranker.name == "cross_encoder"
    assert [item.hit.chunk.id for item in ranked] == ["a", "b"]
    assert ranked[0].rerank_score > 0.9
    assert ranked[1].rerank_score < 0.1
    assert model.pairs == [("daños", "daños por agua"), ("daños", "sin relación")]


def test_http_reranker_accepts_cohere_style_results() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers.get("Authorization")
        seen["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.95},
                    {"index": 0, "relevance_score": 0.2},
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    reranker = HttpReranker(
        "http://rerank.local/v1/rerank", model="bge-reranker", api_key="secret", client=client
    )
    ranked = reranker.rerank("agua", hits(), top_n=2)
    assert [item.hit.chunk.id for item in ranked] == ["b", "a"]
    assert ranked[0].rerank_score == 0.95
    assert seen["authorization"] == "Bearer secret"
    assert seen["payload"]["query"] == "agua"
    assert seen["payload"]["documents"] == ["daños por agua", "sin relación"]


def test_http_reranker_accepts_parallel_scores() -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"scores": [0.1, 0.9]})
        )
    )
    reranker = HttpReranker("http://rerank.local", client=client)
    ranked = reranker.rerank("agua", hits(), top_n=2)
    assert [item.hit.chunk.id for item in ranked] == ["b", "a"]


def test_factory_and_settings_validate_new_providers(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_cross_encoder(*args: Any, **kwargs: Any) -> FakeCrossEncoder:
        del args, kwargs
        return FakeCrossEncoder()

    fake_module = ModuleType("sentence_transformers")
    fake_module.CrossEncoder = fake_cross_encoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    assert isinstance(make_reranker("cross_encoder"), CrossEncoderReranker)
    assert isinstance(make_reranker("http", base_url="http://host"), HttpReranker)
    assert Settings(reranker_provider="cross_encoder").reranker_provider == "cross_encoder"
    with pytest.raises(ValidationError):
        Settings(reranker_provider="http")
    config = ExperimentConfig(
        system_id="s",
        dataset_id="d",
        reranker="http",
        models=ModelsConfig(
            reranker=ModelSpec(
                provider="http",
                model="bge",
                base_url="http://host",
                api_key_env="RAGEVAL_TEST_RERANK_KEY",
            )
        ),
    )
    assert config.reranker == "http"
    monkeypatch.setenv("RAGEVAL_TEST_RERANK_KEY", "from-env")
    spec = SystemSpec(id="sys-13", name="S", kind="local", config={"source_dir": str(tmp_path)})
    adapter = LocalSystemAdapter(spec)
    adapter.configure(config)
    assert adapter.pipeline is not None
    assert adapter._settings().reranker_api_key == "from-env"
