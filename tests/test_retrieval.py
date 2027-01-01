"""Tests for lexical, semantic and hybrid retrieval."""

from __future__ import annotations

import pytest

from rageval.config import Settings
from rageval.domain import Chunk, Document, QueryFilters
from rageval.indexing import HashingEmbeddingProvider, Indexer, MemoryIndexStore
from rageval.retrieval import HybridRetrieval, LexicalRetrieval, RetrievalService, SemanticRetrieval

CORPUS = [
    ("d1", "team-ival", "La póliza cubre daños por agua hasta 1000 EUR."),
    ("d2", "team-legal", "El contrato de arrendamiento comercial dura 12 meses."),
    ("d3", "team-ival", "XQ-42 es el código de la cláusula de incendio."),
    ("d4", "team-legal", "La indemnización se paga en un plazo de 30 días."),
]


def build_service(settings: Settings | None = None) -> RetrievalService:
    settings = settings or Settings(storage_backend="memory")
    provider = HashingEmbeddingProvider(dimension=256)
    store = MemoryIndexStore(provider)
    for document_id, team, text in CORPUS:
        document = Document.from_source(
            f"file:///{document_id}.txt", text, title=document_id, metadata={"team": team}
        )
        chunk = Chunk.create(document_id=document.id, text=text, ordinal=0)
        store.upsert_document(document, [chunk])
    Indexer(store, provider).sync()
    return RetrievalService(store, provider, settings)


def test_lexical_retrieval_ranks_exact_term() -> None:
    service = build_service()
    hits = service.retrieve("XQ-42", mode="lexical", top_k=3)
    assert hits and "XQ-42" in hits[0].chunk.text
    assert len(hits) == 1
    assert all("bm25" in hit.scores_by_strategy for hit in hits)


def test_semantic_retrieval_returns_scored_hits() -> None:
    service = build_service()
    hits = service.retrieve("daños por agua", mode="semantic", top_k=2)
    assert len(hits) == 2
    assert hits[0].score >= hits[1].score
    assert all("semantic" in hit.scores_by_strategy for hit in hits)


def test_hybrid_fusion_combines_both_rankings() -> None:
    service = build_service(Settings(storage_backend="memory", hybrid_alpha=0.5, rrf_k=60))
    hits = service.retrieve("daños por agua XQ-42", mode="hybrid", top_k=4)
    assert len(hits) == 4
    assert [hit.rank for hit in hits] == list(range(1, 5))
    assert any("bm25" in hit.scores_by_strategy for hit in hits)
    assert any("semantic" in hit.scores_by_strategy for hit in hits)
    assert all(hit.score > 0 for hit in hits)


def test_hybrid_weights_change_fusion() -> None:
    lexical_service = build_service(Settings(storage_backend="memory", hybrid_alpha=0.0))
    semantic_service = build_service(Settings(storage_backend="memory", hybrid_alpha=1.0))
    lexical_hits = lexical_service.retrieve("XQ-42", mode="hybrid", top_k=4)
    semantic_hits = semantic_service.retrieve("XQ-42", mode="hybrid", top_k=4)
    lexical_rank = lexical_service.retrieve("XQ-42", mode="lexical")[0].rank
    assert lexical_hits[0].score == pytest.approx(1.0 / (60 + lexical_rank))
    assert semantic_hits[0].chunk.id != lexical_hits[0].chunk.id


def test_filters_apply_to_all_modes() -> None:
    service = build_service()
    filters = QueryFilters(metadata={"team": "team-legal"})
    for mode in ("lexical", "semantic", "hybrid"):
        hits = service.retrieve("arrendamiento", mode=mode, top_k=10, filters=filters)
        assert hits
        assert all(
            service.store.documents[hit.chunk.document_id].metadata["team"] == "team-legal"
            for hit in hits
        )
    assert (
        service.retrieve(
            "arrendamiento",
            mode="hybrid",
            top_k=10,
            filters=QueryFilters(document_ids=("missing",)),
        )
        == []
    )


def test_retrieval_validates_inputs() -> None:
    service = build_service()
    with pytest.raises(ValueError):
        service.retrieve("   ")
    with pytest.raises(ValueError):
        service.retrieve("agua", top_k=0)
    with pytest.raises(ValueError):
        HybridRetrieval(
            LexicalRetrieval(service.store.lexical),
            SemanticRetrieval(service.store.vector, service.provider),
            alpha=2.0,
        )
