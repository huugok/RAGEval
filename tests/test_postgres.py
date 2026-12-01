"""Integration test for the PostgreSQL/pgvector backend.

Set RAGEVAL_TEST_DATABASE_URL to a pgvector database to run it.
"""

from __future__ import annotations

import asyncio
import os

import pytest

from rageval.config import Settings
from rageval.generation import RAGPipeline
from rageval.indexing import HashingEmbeddingProvider, PostgresIndexStore

DSN = os.environ.get("RAGEVAL_TEST_DATABASE_URL", "")


@pytest.mark.skipif(not DSN, reason="RAGEVAL_TEST_DATABASE_URL is not configured")
def test_postgres_ingest_persist_and_reload() -> None:
    provider = HashingEmbeddingProvider(dimension=128)
    store = PostgresIndexStore.load(provider, DSN)
    with store.connection.transaction():
        store.connection.execute("DELETE FROM rag_documents")
        store.connection.execute("DELETE FROM rag_index_meta")
    store.close()
    store = PostgresIndexStore.load(provider, DSN)
    settings = Settings(
        storage_backend="postgres",
        database_url=DSN,
        embedding_dim=128,
        log_json=False,
    )
    pipeline = RAGPipeline(settings, store=store, embedding_provider=provider)
    report, stats = asyncio.run(pipeline.ingest("datasets/golden/documents"))
    assert report.processed == 6 and stats.total_chunks >= 6

    answer = pipeline.answer("¿Cuál es el límite de comida?")
    assert not answer.abstained and answer.citations

    reloaded = PostgresIndexStore.load(provider, DSN)
    assert reloaded.stats()["documents"] >= 6
    assert reloaded.stats()["embeddings"] >= 6
    assert reloaded.lexical.search("límite de comida", 3)
    reloaded.close()
    store.close()


def test_postgres_requires_dsn() -> None:
    with pytest.raises(ValueError):
        PostgresIndexStore(HashingEmbeddingProvider(), "")
