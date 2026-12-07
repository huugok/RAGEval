"""PostgreSQL + pgvector index backend (optional adapter)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from rageval.domain import Chunk, Document, IndexManifest
from rageval.indexing.embeddings import EmbeddingProvider
from rageval.indexing.store import BaseIndexStore, check_manifest

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS rag_documents (
    id TEXT PRIMARY KEY, source_uri TEXT NOT NULL, title TEXT NOT NULL,
    content TEXT NOT NULL, metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_hash TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS rag_chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
    text TEXT NOT NULL, ordinal INTEGER NOT NULL,
    section_path TEXT[] NOT NULL DEFAULT '{}',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS rag_chunks_document_id_idx ON rag_chunks(document_id);
CREATE TABLE IF NOT EXISTS rag_embeddings (
    chunk_id TEXT PRIMARY KEY REFERENCES rag_chunks(id) ON DELETE CASCADE,
    vector vector NOT NULL
);
CREATE TABLE IF NOT EXISTS rag_index_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1), manifest JSONB NOT NULL
);
"""


def vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(repr(float(value)) for value in vector) + "]"


def parse_vector(value: Any) -> list[float]:
    if isinstance(value, list):
        return [float(item) for item in value]
    return [float(item) for item in value.strip("[]").split(",") if item.strip()]


class PostgresIndexStore(BaseIndexStore):
    """Durable store using PostgreSQL with pgvector for embeddings.

    The schema is created on first load. Writes are transactional and embeddings
    are persisted with ``save()`` so a rebuild can be avoided between runs.
    """

    def __init__(self, provider: EmbeddingProvider, dsn: str) -> None:
        super().__init__(provider)
        if not dsn:
            raise ValueError("database_url is required for the postgres backend")
        self.dsn = dsn
        self._connection: Any = None

    @property
    def connection(self) -> Any:
        if self._connection is None or self._connection.closed:
            try:
                import psycopg
            except ImportError as exc:
                raise RuntimeError("install the 'postgres' extra to use this backend") from exc
            self._connection = psycopg.connect(self.dsn)
        return self._connection

    @classmethod
    def load(cls, provider: EmbeddingProvider, dsn: str) -> PostgresIndexStore:
        store = cls(provider, dsn)
        try:
            with store.connection.transaction():
                store.connection.execute(SCHEMA)
                meta = store.connection.execute(
                    "SELECT manifest FROM rag_index_meta WHERE id = 1"
                ).fetchone()
                documents = store.connection.execute("SELECT * FROM rag_documents").fetchall()
                chunks = store.connection.execute("SELECT * FROM rag_chunks").fetchall()
                embeddings = store.connection.execute(
                    "SELECT chunk_id, vector::text FROM rag_embeddings"
                ).fetchall()
        except Exception as exc:
            raise ValueError(
                f"cannot load Postgres index ({type(exc).__name__}); "
                "verify database connectivity and schema"
            ) from exc

        if meta is not None:
            store.manifest = IndexManifest.model_validate(meta[0])
            check_manifest(store.manifest, provider)
        for row in documents:
            document = Document(
                id=row[0], source_uri=row[1], title=row[2], content=row[3],
                metadata=row[4], content_hash=row[5], version=row[6],
            )
            store.documents[document.id] = document
        for row in chunks:
            chunk = Chunk(
                id=row[0], document_id=row[1], text=row[2], ordinal=row[3],
                section_path=tuple(row[4]), metadata=row[5],
            )
            store.chunks[chunk.id] = chunk
        for chunk_id, vector in embeddings:
            store.embeddings[chunk_id] = parse_vector(vector)
        store.rebuild_indexes()
        return store

    def upsert_document(self, document: Document, chunks: Sequence[Chunk]) -> None:
        with self.connection.transaction():
            self.connection.execute(
                "DELETE FROM rag_chunks WHERE document_id = %s", (document.id,)
            )
            self.connection.execute(
                """
                INSERT INTO rag_documents
                    (id, source_uri, title, content, metadata, content_hash, version)
                VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    source_uri = EXCLUDED.source_uri, title = EXCLUDED.title,
                    content = EXCLUDED.content, metadata = EXCLUDED.metadata,
                    content_hash = EXCLUDED.content_hash, version = EXCLUDED.version
                """,
                (
                    document.id, document.source_uri, document.title, document.content,
                    json.dumps(document.metadata), document.content_hash, document.version,
                ),
            )
            for chunk in chunks:
                self.connection.execute(
                    """
                    INSERT INTO rag_chunks (id, document_id, text, ordinal, section_path, metadata)
                    VALUES (%s, %s, %s, %s, %s::text[], %s::jsonb)
                    """,
                    (
                        chunk.id, chunk.document_id, chunk.text, chunk.ordinal,
                        list(chunk.section_path), json.dumps(chunk.metadata),
                    ),
                )
        super().upsert_document(document, chunks)

    def delete_document(self, document_id: str) -> None:
        with self.connection.transaction():
            self.connection.execute("DELETE FROM rag_documents WHERE id = %s", (document_id,))
        super().delete_document(document_id)

    def save(self) -> None:
        with self.connection.transaction():
            self.connection.execute("DELETE FROM rag_embeddings")
            for chunk_id, vector in self.embeddings.items():
                self.connection.execute(
                    "INSERT INTO rag_embeddings (chunk_id, vector) VALUES (%s, %s::vector)",
                    (chunk_id, vector_literal(vector)),
                )
            self.connection.execute(
                """
                INSERT INTO rag_index_meta (id, manifest) VALUES (1, %s::jsonb)
                ON CONFLICT (id) DO UPDATE SET manifest = EXCLUDED.manifest
                """,
                (self.manifest.model_dump_json(),),
            )

    def close(self) -> None:
        if self._connection is not None and not self._connection.closed:
            self._connection.close()
