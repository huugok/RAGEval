"""Shared test fixtures."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from rageval.config import Settings
from rageval.domain import Chunk, Document


class MemorySink:
    """Minimal in-memory DocumentSink for unit tests."""

    def __init__(self) -> None:
        self.documents: dict[str, Document] = {}
        self.chunks: dict[str, list[Chunk]] = {}

    def get_document(self, document_id: str) -> Document | None:
        return self.documents.get(document_id)

    def upsert_document(self, document: Document, chunks: Sequence[Chunk]) -> None:
        self.documents[document.id] = document
        self.chunks[document.id] = list(chunks)

    def delete_document(self, document_id: str) -> None:
        self.documents.pop(document_id, None)
        self.chunks.pop(document_id, None)

    def document_ids(self) -> set[str]:
        return set(self.documents)


@pytest.fixture
def sink() -> MemorySink:
    return MemorySink()


@pytest.fixture
def settings() -> Settings:
    return Settings(storage_backend="memory", log_json=False)
