"""Tests for embeddings, BM25, vector search, indexing and persistence."""

from __future__ import annotations

import math
from pathlib import Path

import httpx
import pytest

from rageval.domain import Chunk, Document, IndexManifest, QueryFilters
from rageval.indexing import (
    HashingEmbeddingProvider,
    Indexer,
    JsonIndexStore,
    LexicalIndex,
    MemoryIndexStore,
    OpenAICompatibleEmbeddingProvider,
    VectorIndex,
    check_manifest,
    normalize,
)


def make_chunk(text: str, document_id: str = "doc", ordinal: int = 0) -> Chunk:
    return Chunk.create(document_id=document_id, text=text, ordinal=ordinal)


def test_hashing_embeddings_are_deterministic_normalized_and_discriminative() -> None:
    provider = HashingEmbeddingProvider(dimension=128)
    a = provider.embed(["daños por agua en la póliza"])
    b = provider.embed(["daños por agua en la póliza"])
    c = provider.embed(["contrato de arrendamiento comercial"])
    assert a == b
    assert len(a[0]) == 128
    assert math.isclose(math.sqrt(sum(x * x for x in a[0])), 1.0, rel_tol=1e-9)
    similarity_same = sum(x * y for x, y in zip(a[0], b[0], strict=True))
    similarity_other = sum(x * y for x, y in zip(a[0], c[0], strict=True))
    assert similarity_same > similarity_other
    assert provider.embed([]) == []
    with pytest.raises(ValueError):
        HashingEmbeddingProvider(dimension=2)


def test_lexical_index_ranks_exact_terms_and_filters() -> None:
    chunks = [
        make_chunk("La póliza cubre daños por agua", "d1"),
        make_chunk("Contrato de arrendamiento comercial", "d2"),
        make_chunk("Exclusiones por negligencia en la póliza", "d1", 1),
    ]
    documents = {
        "d1": Document.from_source("file:///d1.txt", "x", metadata={"team": "ival"}),
        "d2": Document.from_source("file:///d2.txt", "x", metadata={"team": "legal"}),
    }
    index = LexicalIndex()
    index.rebuild(chunks, documents)
    results = index.search("daños por agua", 10)
    assert results[0][0] == chunks[0].id
    assert index.search("término-inexistente", 10) == []
    filtered = index.search("póliza", 10, QueryFilters(metadata={"team": "legal"}))
    assert filtered == []
    assert index.search("póliza", 1)[0][0] in {chunks[0].id, chunks[2].id}


def test_vector_index_cosine_search_and_filters() -> None:
    provider = HashingEmbeddingProvider(dimension=128)
    chunks = [make_chunk("daños por agua", "d1"), make_chunk("arrendamiento comercial", "d2")]
    vectors = provider.embed([chunk.text for chunk in chunks])
    embeddings = {
        chunk.id: vector for chunk, vector in zip(chunks, vectors, strict=True)
    }
    documents = {"d1": Document.from_source("file:///d1.txt", "x")}
    index = VectorIndex(128)
    index.rebuild(embeddings, {chunk.id: chunk for chunk in chunks}, documents)
    results = index.search(provider.embed(["daños por agua"])[0], 2)
    assert results[0][0] == chunks[0].id
    filtered = index.search(
        provider.embed(["daños por agua"])[0], 2, QueryFilters(document_ids=("d2",))
    )
    assert [chunk_id for chunk_id, _ in filtered] == [chunks[1].id]
    with pytest.raises(ValueError):
        index.search([0.1, 0.2], 2)
    assert math.isclose(float(normalize([3.0, 4.0])[0]), 0.6, rel_tol=1e-9)


def test_indexer_is_incremental_and_snapshot_is_consistent(tmp_path: Path) -> None:
    provider = HashingEmbeddingProvider(dimension=128)
    store = MemoryIndexStore(provider)
    indexer = Indexer(store, provider)
    doc = Document.from_source("file:///a.txt", "uno dos tres")
    chunk = make_chunk("uno dos tres", doc.id)
    store.upsert_document(doc, [chunk])

    first = indexer.sync()
    assert first.embedded == 1 and first.removed == 0
    assert indexer.sync().embedded == 0

    doc2 = Document.from_source("file:///b.txt", "cuatro cinco")
    chunk2 = make_chunk("cuatro cinco", doc2.id, 1)
    store.upsert_document(doc2, [chunk2])
    second = indexer.sync()
    assert second.embedded == 1 and second.total_chunks == 2

    del store.chunks[chunk2.id]
    third = indexer.sync()
    assert third.removed == 1 and third.total_chunks == 1
    assert chunk2.id not in store.embeddings


def test_json_snapshot_roundtrip_and_manifest_validation(tmp_path: Path) -> None:
    provider = HashingEmbeddingProvider(dimension=128)
    path = tmp_path / "index.json"
    store = JsonIndexStore(provider, path)
    doc = Document.from_source("file:///a.txt", "contenido")
    chunk = make_chunk("contenido", doc.id)
    store.upsert_document(doc, [chunk])
    Indexer(store, provider).sync()
    store.save()

    loaded = JsonIndexStore.load(provider, path)
    assert loaded.get_document(doc.id) is not None
    assert loaded.chunks[chunk.id].text == "contenido"
    assert loaded.lexical.search("contenido", 1)[0][0] == chunk.id
    assert loaded.vector.search(loaded.embeddings[chunk.id], 1)[0][0] == chunk.id

    with pytest.raises(ValueError, match="different embedding"):
        JsonIndexStore.load(HashingEmbeddingProvider(dimension=64), path)
    with pytest.raises(ValueError, match="different embedding"):
        check_manifest(
            IndexManifest(
                embedding_provider="hashing", embedding_model="other", embedding_dim=128
            ),
            provider,
        )
    assert JsonIndexStore.load(provider, tmp_path / "missing.json").documents == {}


def test_openai_compatible_embedding_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    import rageval.indexing.embeddings as module

    original_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/embeddings")
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 0, "embedding": [0.1, 0.2]},
                    {"index": 1, "embedding": [0.3, 0.4]},
                ]
            },
        )

    monkeypatch.setattr(
        module.httpx,
        "Client",
        lambda *args, **kwargs: original_client(transport=httpx.MockTransport(handler)),
    )
    provider = OpenAICompatibleEmbeddingProvider("http://localhost:1234/v1", "model-x")
    vectors = provider.embed(["a", "b"])
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert provider.dimension == 2
