"""Structural protocols that decouple pipeline stages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from rageval.domain.models import Chunk, Document


@runtime_checkable
class DocumentSink(Protocol):
    """Storage contract used by ingestion and indexing."""

    def get_document(self, document_id: str) -> Document | None: ...

    def upsert_document(self, document: Document, chunks: Sequence[Chunk]) -> None: ...

    def delete_document(self, document_id: str) -> None: ...

    def document_ids(self) -> set[str]: ...
