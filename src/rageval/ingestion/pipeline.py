"""Ingestion orchestration: normalize, deduplicate, version and persist."""

from __future__ import annotations

from pydantic import BaseModel, Field

from rageval.config import Settings
from rageval.domain import Chunk, Document
from rageval.domain.protocols import DocumentSink
from rageval.ingestion.base import RawSource, SourceConnector
from rageval.logging import get_logger
from rageval.processing import ChunkingStrategy, HeadingAwareChunker, parser_for

logger = get_logger(__name__)

IngestionStatus = str  # created | updated | unchanged | deleted | failed


class IngestionOutcome(BaseModel):
    source_id: str
    document_id: str = ""
    status: IngestionStatus
    chunk_count: int = 0
    version: int = 0
    error: str = ""


class IngestionReport(BaseModel):
    outcomes: list[IngestionOutcome] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @property
    def processed(self) -> int:
        return sum(1 for item in self.outcomes if item.status in {"created", "updated"})


class IngestionPipeline:
    """Turns connector output into versioned documents and chunks."""

    def __init__(
        self,
        sink: DocumentSink,
        settings: Settings,
        chunker: ChunkingStrategy | None = None,
    ) -> None:
        self.sink = sink
        self.settings = settings
        self.chunker = chunker or HeadingAwareChunker(
            settings.chunk_size, settings.chunk_overlap, settings.min_chunk_chars
        )

    def ingest_source(self, raw: RawSource) -> IngestionOutcome:
        document = Document.from_source(
            raw.source_id,
            raw.content,
            title=raw.title or None,
            metadata=raw.metadata,
        )
        existing = self.sink.get_document(document.id)
        if existing is not None and existing.content_hash == document.content_hash:
            return IngestionOutcome(
                source_id=raw.source_id,
                document_id=document.id,
                status="unchanged",
                version=existing.version,
            )

        if existing is not None:
            document = document.with_version(existing.version + 1)

        parsed = parser_for(document).parse(document)
        chunks: list[Chunk] = self.chunker.chunk(parsed)
        self.sink.upsert_document(document, chunks)
        logger.info(
            "document ingested",
            document_id=document.id,
            version=document.version,
            chunks=len(chunks),
            status="updated" if existing else "created",
        )
        return IngestionOutcome(
            source_id=raw.source_id,
            document_id=document.id,
            status="updated" if existing else "created",
            chunk_count=len(chunks),
            version=document.version,
        )

    async def ingest(self, connector: SourceConnector, *, prune: bool = False) -> IngestionReport:
        """Ingest all connector sources. Failures are isolated per source."""
        report = IngestionReport()
        source_ids = await connector.list_sources()

        for source_id in source_ids:
            try:
                raw = await connector.read(source_id)
                outcome = self.ingest_source(raw)
            except (OSError, UnicodeError, ValueError) as exc:
                message = f"{source_id}: {exc}"
                report.errors.append(message)
                report.outcomes.append(
                    IngestionOutcome(source_id=source_id, status="failed", error=str(exc))
                )
                logger.warning("source ingestion failed", source_id=source_id, error=str(exc))
                continue
            report.outcomes.append(outcome)

        if prune:
            kept_ids = {
                outcome.document_id for outcome in report.outcomes if outcome.status != "failed"
            }
            for document_id in self.sink.document_ids() - kept_ids:
                self.sink.delete_document(document_id)
                report.outcomes.append(
                    IngestionOutcome(
                        source_id=document_id, document_id=document_id, status="deleted"
                    )
                )
        return report
