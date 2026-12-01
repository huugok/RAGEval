"""Tests for reranking providers, filtering and context selection."""

from __future__ import annotations

import json

import httpx
import pytest

from rageval.config import Settings
from rageval.domain import Chunk, Evidence, SearchHit
from rageval.reranking import (
    CohereReranker,
    ContextSelector,
    LexicalReranker,
    NoopReranker,
    RerankingService,
    make_reranker,
)


def hit(text: str, document_id: str, score: float) -> SearchHit:
    return SearchHit(
        chunk=Chunk.create(document_id=document_id, text=text, ordinal=0),
        score=score,
    )


def test_lexical_reranker_reorders_candidates() -> None:
    hits = [
        hit("Contrato de arrendamiento comercial", "d1", 0.9),
        hit("La póliza cubre daños por agua", "d2", 0.8),
    ]
    reranked = LexicalReranker().rerank("daños por agua", hits, top_n=2)
    assert "póliza" in reranked[0].hit.chunk.text
    assert 0.0 <= reranked[0].rerank_score <= 1.0
    assert NoopReranker().rerank("x", hits, 2)[0].hit.chunk.id == hits[0].chunk.id
    assert make_reranker("lexical").name == "lexical"
    with pytest.raises(ValueError):
        make_reranker("unknown")


def test_reranking_service_filters_weak_evidence() -> None:
    settings = Settings(reranker_provider="lexical", min_rerank_score=0.5, reranker_top_n=5)
    service = RerankingService(settings)
    hits = [
        hit("La póliza cubre daños por agua", "d1", 0.8),
        hit("Contrato comercial", "d2", 0.7),
    ]
    evidence = service.rerank("daños por agua", hits)
    assert len(evidence) == 1
    assert "póliza" in evidence[0].excerpt
    with pytest.raises(ValueError):
        service.rerank("x", hits, top_n=0)


def test_context_selector_diversifies_and_respects_budget() -> None:
    evidence = [
        Evidence(
            hit=hit(f"Texto del documento uno {index}", "d1", 1.0 - index / 10),
            rerank_score=0.9,
        )
        for index in range(4)
    ]
    evidence.append(
        Evidence(hit=hit("Texto del documento dos", "d2", 0.8), rerank_score=0.8)
    )
    selected = ContextSelector(max_chars=80, max_per_document=1).select(evidence)
    assert len(selected) == 2
    assert {item.hit.chunk.document_id for item in selected} == {"d1", "d2"}
    truncated = ContextSelector(max_chars=10).select(evidence[:1])
    assert len(truncated[0].excerpt) <= 11
    assert ContextSelector(max_chars=80).select([]) == []
    with pytest.raises(ValueError):
        ContextSelector(max_chars=0)


def test_cohere_reranker_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    original_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/rerank"
        payload = json.loads(request.content)
        assert payload["model"] == "rerank-test"
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.95},
                    {"index": 0, "relevance_score": 0.2},
                ]
            },
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: original_client(transport=httpx.MockTransport(handler)),
    )
    hits = [hit("uno", "d1", 0.5), hit("dos", "d2", 0.4)]
    reranked = CohereReranker("key", "rerank-test", "http://localhost:9999").rerank("q", hits, 2)
    assert "dos" in reranked[0].hit.chunk.text
    assert reranked[0].rerank_score == pytest.approx(0.95)
    assert CohereReranker("key").rerank("q", [], 2) == []
