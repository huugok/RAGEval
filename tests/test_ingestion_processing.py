"""Tests for parsing, chunking and ingestion."""

from __future__ import annotations

import asyncio

import pytest

from rageval.config import Settings
from rageval.domain import Document
from rageval.ingestion import IngestionPipeline, LocalDirectoryConnector, RawSource
from rageval.processing import HeadingAwareChunker, MarkdownParser, PlainTextParser, parser_for
from tests.conftest import MemorySink

SAMPLE = """# Póliza de seguro

La póliza cubre daños por agua y骑 incendio. Consulte las exclusiones.

## Exclusiones

No se cubren daños causados por negligencia.

| Concepto | Límite |
| --- | --- |
| Agua | 1000 EUR |

```python
print("hola")
```

![Logo](assets/logo.png)
"""


def test_markdown_parser_extracts_structure() -> None:
    doc = Document.from_source("file:///policy.md", SAMPLE)
    parsed = MarkdownParser().parse(doc)
    kinds = [block.kind for block in parsed.blocks]
    assert "heading" in kinds and "table" in kinds and "code" in kinds and "image" in kinds
    table = next(block for block in parsed.blocks if block.kind == "table")
    assert "1000 EUR" in table.text
    assert table.section_path == ("Póliza de seguro", "Exclusiones")
    image = next(block for block in parsed.blocks if block.kind == "image")
    assert image.metadata is not None and image.metadata["asset_path"] == "assets/logo.png"
    assert parser_for(doc).name == "markdown"
    assert parser_for(Document.from_source("file:///a.txt", "x")).name == "text"


def test_plain_text_parser_splits_paragraphs() -> None:
    doc = Document.from_source("file:///a.txt", "uno\n\ndos\n\ntres")
    assert len(PlainTextParser().parse(doc).blocks) == 3


def test_chunker_preserves_sections_and_overlap() -> None:
    doc = Document.from_source("file:///a.md", SAMPLE)
    parsed = MarkdownParser().parse(doc)
    chunks = HeadingAwareChunker(chunk_size=70, overlap=20, min_chunk_chars=10).chunk(parsed)
    assert chunks
    assert all(chunk.ordinal == index for index, chunk in enumerate(chunks))
    assert any(
        chunk.section_path and chunk.section_path[0] == "Póliza de seguro" for chunk in chunks
    )
    assert any("1000 EUR" in chunk.text for chunk in chunks)
    assert any(chunk.metadata.get("kind") == "table" for chunk in chunks)
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    with pytest.raises(ValueError):
        HeadingAwareChunker(chunk_size=50, overlap=50)


def test_chunker_handles_very_long_sentences_without_loss() -> None:
    text = "Palabra " * 300
    doc = Document.from_source("file:///long.txt", text)
    chunks = HeadingAwareChunker(chunk_size=100, overlap=10, min_chunk_chars=10).chunk(
        PlainTextParser().parse(doc)
    )
    assert sum(chunk.text.count("Palabra") for chunk in chunks) >= 300


def test_ingestion_is_idempotent_and_versions_changes(sink: MemorySink, settings: Settings) -> None:
    pipeline = IngestionPipeline(sink, settings)
    first = pipeline.ingest_source(
        RawSource(
            source_id="file:///a.md", content=SAMPLE, title="Póliza"
        )
    )
    assert first.status == "created" and first.version == 1
    again = pipeline.ingest_source(
        RawSource(
            source_id="file:///a.md", content=SAMPLE, title="Póliza"
        )
    )
    assert again.status == "unchanged" and len(sink.chunks[first.document_id]) == first.chunk_count

    changed = pipeline.ingest_source(
        RawSource(
            source_id="file:///a.md", content=SAMPLE + "\nNueva cláusula.", title="Póliza"
        )
    )
    assert changed.status == "updated" and changed.version == 2


def test_local_connector_lists_reads_and_rejects_escapes(tmp_path: object) -> None:
    from pathlib import Path

    root = Path(tmp_path)  # type: ignore[arg-type]
    (root / "sub").mkdir()
    (root / "sub" / "a.md").write_text("# Hola\n\nContenido.", encoding="utf-8")
    (root / ".hidden.md").write_text("oculto", encoding="utf-8")
    connector = LocalDirectoryConnector(root)

    sources = asyncio.run(connector.list_sources())
    assert sources == ["sub/a.md"]
    raw = asyncio.run(connector.read("sub/a.md"))
    assert raw.source_id.endswith("/sub/a.md") and "Contenido" in raw.content
    with pytest.raises(ValueError):
        asyncio.run(connector.read("../secret.md"))
    with pytest.raises(ValueError):
        LocalDirectoryConnector(root / "missing")


def test_ingestion_report_prunes_removed_documents(sink: MemorySink, settings: Settings) -> None:
    pipeline = IngestionPipeline(sink, settings)
    doc = Document.from_source("file:///old.md", "texto viejo")
    sink.upsert_document(doc, [])
    report = asyncio.run(pipeline.ingest(LocalDirectoryConnector(_empty_dir()), prune=True))
    assert any(outcome.status == "deleted" for outcome in report.outcomes)
    assert doc.id not in sink.documents


def _empty_dir() -> object:
    import tempfile

    return tempfile.mkdtemp(prefix="rageval-empty-")
