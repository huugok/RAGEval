"""Versioned, consistent index storage with atomic snapshots."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from rageval.domain import Chunk, Document, IndexManifest
from rageval.domain.protocols import DocumentSink
from rageval.indexing.embeddings import EmbeddingProvider
from rageval.indexing.lexical import LexicalIndex
from rageval.indexing.vector import VectorIndex
from rageval.logging import get_logger

logger = get_logger(__name__)


class IndexSnapshot(BaseModel):
    manifest: IndexManifest
    documents: dict[str, Document]
    chunks: dict[str, Chunk]
    embeddings: dict[str, list[float]]


def check_manifest(manifest: IndexManifest, provider: EmbeddingProvider) -> None:
    """Reject indexes built with an incompatible embedding configuration."""
    if manifest.schema_version != 1:
        raise ValueError(f"unsupported index schema version: {manifest.schema_version}")
    if (
        manifest.embedding_provider != provider.name
        or manifest.embedding_model != provider.model
        or manifest.embedding_dim != provider.dimension
    ):
        raise ValueError(
            "index was built with a different embedding provider/model/dimension: "
            f"{manifest.embedding_provider}/{manifest.embedding_model}/{manifest.embedding_dim} "
            f"vs {provider.name}/{provider.model}/{provider.dimension}"
        )


class BaseIndexStore:
    """Shared implementation of the document/chunk storage contract."""

    def __init__(self, provider: EmbeddingProvider) -> None:
        self.provider = provider
        self.manifest = IndexManifest(
            embedding_provider=provider.name,
            embedding_model=provider.model,
            embedding_dim=provider.dimension,
        )
        self.documents: dict[str, Document] = {}
        self.chunks: dict[str, Chunk] = {}
        self.embeddings: dict[str, list[float]] = {}
        self.lexical = LexicalIndex()
        self.vector = VectorIndex(provider.dimension)

    def get_document(self, document_id: str) -> Document | None:
        return self.documents.get(document_id)

    def document_ids(self) -> set[str]:
        return set(self.documents)

    def upsert_document(self, document: Document, chunks: Sequence[Chunk]) -> None:
        stale = {chunk.id for chunk in self.chunks.values() if chunk.document_id == document.id}
        for chunk_id in stale:
            self.chunks.pop(chunk_id, None)
            self.embeddings.pop(chunk_id, None)
        self.documents[document.id] = document
        for chunk in chunks:
            self.chunks[chunk.id] = chunk
        self.manifest.document_hashes[document.id] = document.content_hash
        logger.debug(
            "document upserted", document_id=document.id, chunks=len(chunks), stale=len(stale)
        )

    def delete_document(self, document_id: str) -> None:
        for chunk_id, chunk in list(self.chunks.items()):
            if chunk.document_id == document_id:
                del self.chunks[chunk_id]
                self.embeddings.pop(chunk_id, None)
        self.documents.pop(document_id, None)
        self.manifest.document_hashes.pop(document_id, None)

    def rebuild_indexes(self) -> None:
        self.lexical.rebuild(self.chunks.values(), self.documents)
        self.vector.dimension = self.manifest.embedding_dim
        self.vector.rebuild(self.embeddings, self.chunks, self.documents)
        self.manifest.chunk_count = len(self.chunks)

    def snapshot(self) -> IndexSnapshot:
        return IndexSnapshot(
            manifest=self.manifest,
            documents=self.documents,
            chunks=self.chunks,
            embeddings=self.embeddings,
        )

    def load_snapshot(self, snapshot: IndexSnapshot) -> None:
        check_manifest(snapshot.manifest, self.provider)
        self.manifest = snapshot.manifest
        self.documents = snapshot.documents
        self.chunks = snapshot.chunks
        self.embeddings = snapshot.embeddings
        self.rebuild_indexes()

    def save(self) -> None:
        """Persist state; no-op for in-memory stores."""

    def stats(self) -> dict[str, Any]:
        return {
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "embeddings": len(self.embeddings),
            "embedding_provider": self.manifest.embedding_provider,
            "embedding_model": self.manifest.embedding_model,
            "dimension": self.manifest.embedding_dim,
        }


class MemoryIndexStore(BaseIndexStore):
    """Ephemeral store for tests and short-lived jobs."""


class JsonIndexStore(BaseIndexStore):
    """Single versioned snapshot file with atomic replacement."""

    def __init__(self, provider: EmbeddingProvider, path: str | Path) -> None:
        super().__init__(provider)
        self.path = Path(path).expanduser()

    @classmethod
    def load(cls, provider: EmbeddingProvider, path: str | Path) -> JsonIndexStore:
        store = cls(provider, path)
        if not store.path.exists():
            return store
        try:
            payload = json.loads(store.path.read_text(encoding="utf-8"))
            store.load_snapshot(IndexSnapshot.model_validate(payload))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load index snapshot {store.path}: {exc}") from exc
        logger.info(
            "index loaded",
            path=str(store.path),
            documents=len(store.documents),
            chunks=len(store.chunks),
        )
        return store

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.snapshot().model_dump_json()
        fd, temporary = tempfile.mkstemp(dir=self.path.parent, prefix=".index-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        except Exception:
            Path(temporary).unlink(missing_ok=True)
            raise
        logger.debug("index snapshot saved", path=str(self.path), chunks=len(self.chunks))


def make_store(
    backend: str, provider: EmbeddingProvider, *, path: str = "", database_url: str = ""
) -> DocumentSink:
    if backend == "memory":
        return MemoryIndexStore(provider)
    if backend == "postgres":
        from rageval.indexing.postgres import PostgresIndexStore

        return PostgresIndexStore.load(provider, database_url)
    if backend == "json":
        if not path:
            raise ValueError("path is required for the json backend")
        return JsonIndexStore.load(provider, path)
    raise ValueError(f"unknown storage backend: {backend}")
