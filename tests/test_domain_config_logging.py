"""Tests for domain contracts, settings validation and logging."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from rageval.config import Settings
from rageval.domain import Answer, Chunk, Document, IndexManifest, QueryFilters, SearchHit
from rageval.logging import bind_request_id, configure_logging, get_logger, get_request_id


def test_document_identity_is_stable_and_versioned() -> None:
    doc = Document.from_source("s3://bucket/a b.pdf", "hello world", metadata={"lang": "es"})
    same = Document.from_source("s3://bucket/a b.pdf", "hello world")
    changed = Document.from_source("s3://bucket/a b.pdf", "hello there")

    assert same.id == doc.id
    assert same.content_hash == doc.content_hash
    assert changed.content_hash != doc.content_hash
    assert doc.source_uri == "s3://bucket/a b.pdf"
    assert doc.metadata == {"lang": "es"}
    assert doc.with_version(2).version == 2


def test_chunk_ids_are_content_addressed() -> None:
    a = Chunk.create(document_id="doc1", text="texto", ordinal=0)
    b = Chunk.create(document_id="doc1", text="texto", ordinal=0)
    c = Chunk.create(document_id="doc1", text="otro", ordinal=0)
    assert a.id == b.id
    assert a.id != c.id
    with pytest.raises(ValidationError):
        Chunk.create(document_id="doc1", text="x", ordinal=-1)


def test_filters_match_chunk_and_document_metadata() -> None:
    doc = Document.from_source("file:///a.md", "x", title="Manual", metadata={"team": "ival"})
    chunk = Chunk.create(document_id=doc.id, text="x", ordinal=0, metadata={"kind": "table"})
    filters = QueryFilters(
        document_ids=(doc.id,), metadata={"team": "ival"}, metadata_contains={"title": "manu"}
    )
    assert filters.matches(chunk, doc)
    assert not filters.matches(chunk, doc.model_copy(update={"metadata": {"team": "other"}}))
    assert not QueryFilters(document_ids=("other",)).matches(chunk, doc)


def test_answer_requires_citations_unless_abstaining() -> None:
    with pytest.raises(ValidationError):
        Answer(query="q", text="una respuesta", confidence=0.8)
    abstained = Answer(query="q", text="", abstained=True, abstention_reason="no_results")
    assert abstained.abstained
    with pytest.raises(ValidationError):
        Answer(query="q", text="", abstained=True)
    with pytest.raises(ValidationError):
        Answer(query="q", text="x", confidence=1.5, abstained=True, abstention_reason="no_results")


def test_hit_and_manifest_validation() -> None:
    chunk = Chunk.create(document_id="d", text="t", ordinal=0)
    hit = SearchHit(chunk=chunk, score=0.5, rank=1)
    assert hit.scores_by_strategy == {}
    with pytest.raises(ValidationError):
        SearchHit(chunk=chunk, score=0.5, rank=-1)
    manifest = IndexManifest(embedding_provider="hashing", embedding_model="v1", embedding_dim=384)
    assert manifest.schema_version == 1


def test_settings_defaults_and_relationships(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(Settings.model_fields):
        monkeypatch.delenv(f"RAG_{key.upper()}", raising=False)
    settings = Settings()
    assert settings.retrieval_mode == "hybrid"
    assert settings.embedding_provider == "hashing"
    assert "api_key" not in settings.public_dict()
    with pytest.raises(ValidationError):
        Settings(top_k=20, candidate_k=10)
    with pytest.raises(ValidationError):
        Settings(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValidationError):
        Settings(storage_backend="postgres")  # type: ignore[arg-type]


def test_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_TOP_K", "7")
    monkeypatch.setenv("RAG_HYBRID_ALPHA", "0.8")
    settings = Settings()
    assert settings.top_k == 7
    assert settings.hybrid_alpha == 0.8


def test_logging_is_json_and_redacts_secrets(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import rageval.logging as logging_module

    monkeypatch.setattr(logging_module, "_configured", False)
    configure_logging(Settings(log_level="INFO", log_json=True))
    bind_request_id("req-123")
    get_logger("test").info("consulta", api_key="super-secreto", query="hola")
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["request_id"] == "req-123"
    assert payload["api_key"] == "***"
    assert payload["query"] == "hola"
    assert get_request_id() == "req-123"
