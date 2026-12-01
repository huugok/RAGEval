"""Configurable structural chunking strategies."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from rageval.domain import Chunk
from rageval.processing.parsing import Block, ParsedDocument

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?¡¿。])\s+|\n+|(?<=[！？])\s+")  # noqa: RUF001


@runtime_checkable
class ChunkingStrategy(Protocol):
    name: str

    def chunk(self, parsed: ParsedDocument) -> list[Chunk]: ...


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping punctuation and dropping empties."""
    return [part.strip() for part in _SENTENCE_BOUNDARY.split(text) if part.strip()]


def split_long_unit(text: str, max_chars: int) -> list[str]:
    """Split an oversized unit on word boundaries without losing content."""
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    current: list[str] = []
    length = 0
    for word in text.split():
        extra = len(word) + (1 if current else 0)
        if current and length + extra > max_chars:
            parts.append(" ".join(current))
            current, length = [], 0
        current.append(word)
        length += extra
    if current:
        parts.append(" ".join(current))
    return parts


class _ChunkBuilder:
    """Accumulates units into chunks with bounded overlap."""

    def __init__(self, document_id: str, chunk_size: int, overlap: int, min_chars: int) -> None:
        self.document_id = document_id
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chars = min_chars
        self.chunks: list[Chunk] = []
        self.current: list[str] = []
        self.length = 0
        self.section: tuple[str, ...] = ()
        self.kind = "paragraph"

    def flush(self) -> None:
        text = "\n".join(self.current).strip()
        if not text:
            return
        if len(text) < self.min_chars and self.chunks:
            self.chunks[-1] = self.chunks[-1].model_copy(
                update={"text": f"{self.chunks[-1].text}\n{text}"}
            )
        else:
            self.chunks.append(
                Chunk.create(
                    document_id=self.document_id,
                    text=text,
                    ordinal=len(self.chunks),
                    section_path=self.section,
                    metadata={"section": " > ".join(self.section), "kind": self.kind},
                )
            )
        carry: list[str] = []
        carried = 0
        for unit in reversed(self.current):
            if carried + len(unit) + 1 > self.overlap:
                break
            carry.insert(0, unit)
            carried += len(unit) + 1
        self.current = carry
        self.length = carried

    def add(self, text: str, section: tuple[str, ...], kind: str) -> None:
        if section != self.section and self.current:
            self.flush()
        self.section = section
        self.kind = kind
        for unit in split_long_unit(text, self.chunk_size):
            extra = len(unit) + (1 if self.current else 0)
            if self.current and self.length + extra > self.chunk_size:
                self.flush()
            self.current.append(unit)
            self.length += extra


class HeadingAwareChunker:
    """Groups blocks by document section, then splits on sentence boundaries.

    Preserves heading paths in chunk metadata and carries a bounded overlap so
    facts spanning a boundary remain retrievable.
    """

    name = "heading-aware"

    def __init__(
        self, chunk_size: int = 900, overlap: int = 150, min_chunk_chars: int = 80
    ) -> None:
        if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
            raise ValueError("require chunk_size >= 1 and 0 <= overlap < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_chars = min_chunk_chars

    def chunk(self, parsed: ParsedDocument) -> list[Chunk]:
        builder = _ChunkBuilder(
            parsed.document.id, self.chunk_size, self.overlap, self.min_chunk_chars
        )
        for block in parsed.blocks:
            if not block.text.strip():
                continue
            if block.kind in {"table", "code", "image"}:
                units = split_long_unit(block.text, self.chunk_size)
            else:
                units = split_sentences(block.text)
            for unit in units:
                builder.add(unit, block.section_path, block.kind)
        builder.flush()
        return builder.chunks


class RecursiveChunker:
    """Fallback strategy: split by paragraph, then sentence, then word."""

    name = "recursive"

    def __init__(
        self, chunk_size: int = 900, overlap: int = 150, min_chunk_chars: int = 80
    ) -> None:
        self.chunker = HeadingAwareChunker(chunk_size, overlap, min_chunk_chars)

    def chunk(self, parsed: ParsedDocument) -> list[Chunk]:
        flat = ParsedDocument(
            parsed.document,
            tuple(Block(block.text, block.kind, ()) for block in parsed.blocks),
        )
        return self.chunker.chunk(flat)


def make_chunker(
    strategy: str = "heading-aware",
    *,
    chunk_size: int = 900,
    overlap: int = 150,
    min_chunk_chars: int = 80,
) -> ChunkingStrategy:
    if strategy in {"heading-aware", "heading_aware"}:
        return HeadingAwareChunker(chunk_size, overlap, min_chunk_chars)
    if strategy in {"recursive", "fixed"}:
        return RecursiveChunker(chunk_size, overlap, min_chunk_chars)
    raise ValueError(f"unknown chunking strategy: {strategy}")


def blocks_to_text(blocks: Sequence[Block]) -> str:
    return "\n\n".join(block.text for block in blocks if block.text.strip())
