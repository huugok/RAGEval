"""Chunking-independent relevance resolution against gold text spans.

A retrieved chunk is relevant when it covers enough of a gold excerpt, not when
its identifier or keywords happen to match a dataset annotation. Text is
normalised so formatting differences (accents, thousands separators, currency
names) do not change the judgement.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from rageval.evaluation.datasets import GoldSpan

_TOKEN = re.compile(r"[a-z0-9]+")


class RetrievedLike(Protocol):
    """The retrieval fields needed to judge relevance."""

    @property
    def chunk_id(self) -> str: ...

    @property
    def text(self) -> str: ...

    @property
    def document_id(self) -> str: ...

    @property
    def source_uri(self) -> str: ...


def normalize_text(value: str) -> str:
    """Reduce a passage to comparable tokens."""
    text = value.casefold().replace("€", " eur ").replace("$", " usd ")
    text = re.sub(r"\beuros?\b", "eur", text)
    text = "".join(
        character
        for character in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(character)
    )
    text = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", text)
    return " ".join(_TOKEN.findall(text))


def span_overlap(gold: str, candidate: str) -> float:
    """Share of the shorter passage that appears as one contiguous excerpt.

    Using the shorter passage keeps the judgement stable when a gold span is
    split across chunks: a chunk covering part of the excerpt still counts,
    while an unrelated chunk with a couple of common words does not.
    """
    expected = normalize_text(gold)
    actual = normalize_text(candidate)
    shorter = min(len(expected), len(actual))
    if shorter == 0:
        return 0.0
    match = SequenceMatcher(None, expected, actual, autojunk=False).find_longest_match(
        0, len(expected), 0, len(actual)
    )
    return match.size / shorter


def _document_key(value: str) -> str:
    if not value:
        return ""
    return Path(value.replace("\\", "/")).stem.casefold()


def document_matches(span: GoldSpan, item: RetrievedLike) -> bool:
    """Accept an item when the document is unknown or identifies the same file."""
    if not span.document_id or not item.document_id:
        return True
    expected = _document_key(span.document_id)
    actual = _document_key(item.document_id)
    source = _document_key(item.source_uri)
    return expected == actual or actual.endswith(expected) or source == expected


@lru_cache(maxsize=512)
def _read_document(corpus: str, document: str) -> str:
    source = Path(corpus)
    if source.is_file():
        files = [source]
    elif source.is_dir():
        files = sorted(path for path in source.rglob("*") if path.is_file())
    else:
        return ""
    for path in files:
        if document not in {_document_key(path.stem), _document_key(str(path))}:
            continue
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
    return ""


def span_text(span: GoldSpan, corpus_source: str | Path = "") -> str:
    """Read the gold excerpt from the case or from the corpus at its offsets."""
    if span.text.strip():
        return span.text
    if not span.document_id or not corpus_source:
        return ""
    corpus = str(Path(corpus_source).expanduser().resolve())
    content = _read_document(corpus, _document_key(span.document_id))
    if span.end > len(content):
        return ""
    excerpt = content[span.start : span.end]
    return excerpt if excerpt.strip() else ""


def resolve_by_spans(
    resolved_spans: Iterable[tuple[GoldSpan, str]],
    items: Sequence[RetrievedLike],
    threshold: float,
) -> list[str]:
    """Return the chunk ids that cover at least one gold excerpt."""
    spans = [(span, gold) for span, gold in resolved_spans if gold.strip()]
    relevant: set[str] = set()
    for item in items:
        if any(
            document_matches(span, item) and span_overlap(gold, item.text) >= threshold
            for span, gold in spans
        ):
            relevant.add(item.chunk_id)
    return sorted(relevant)
