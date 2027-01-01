"""Chunking-independent relevance matching against golden documentation spans."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from rageval.corpus import CorpusDocument
from rageval.models import GoldSpan, RetrievedItem
from rageval.text import normalize_text

_OVERLAP_STOPWORDS = frozenset(
    {
        "a",
        "al",
        "and",
        "de",
        "del",
        "el",
        "en",
        "for",
        "la",
        "las",
        "los",
        "of",
        "por",
        "the",
        "to",
        "un",
        "una",
        "y",
    }
)


@dataclass(frozen=True, slots=True)
class SpanMatchResult:
    """Matching between a case's gold spans and an ordered list of retrieved chunks."""

    item_matched_spans: tuple[tuple[int, ...], ...]
    span_first_rank: tuple[int | None, ...]

    @property
    def first_hit_rank(self) -> int | None:
        ranks = [rank for rank in self.span_first_rank if rank is not None]
        return min(ranks) if ranks else None

    @property
    def matched_chunk_indices(self) -> list[int]:
        return [idx for idx, spans in enumerate(self.item_matched_spans) if spans]


@lru_cache(maxsize=16384)
def span_overlap(gold: str, candidate: str) -> float:
    """Share of the shorter normalized passage in the longest contiguous match.

    Requires at least two non-stopword content tokens so tiny coincidental matches
    do not count as relevant.
    """
    expected = normalize_text(gold)
    actual = normalize_text(candidate)
    shorter_len = min(len(expected), len(actual))
    if shorter_len == 0:
        return 0.0
    if expected in actual:
        content_tokens = sum(token not in _OVERLAP_STOPWORDS for token in expected.split())
        return 1.0 if content_tokens >= 2 else 0.0
    if actual in expected:
        content_tokens = sum(token not in _OVERLAP_STOPWORDS for token in actual.split())
        return 1.0 if content_tokens >= 2 else 0.0
    match = SequenceMatcher(None, expected, actual, autojunk=False).find_longest_match(
        0, len(expected), 0, len(actual)
    )
    matched_tokens = expected[match.a : match.a + match.size].split()
    content_tokens = sum(token not in _OVERLAP_STOPWORDS for token in matched_tokens)
    return match.size / shorter_len if content_tokens >= 2 else 0.0


def _doc_key(value: str) -> str:
    if not value:
        return ""
    cleaned = value.replace("\\", "/").strip()
    if "://" in cleaned:
        cleaned = cleaned.split("://", 1)[1]
    return Path(cleaned).stem.casefold()


def _rel_no_ext(value: str) -> str:
    if not value:
        return ""
    cleaned = value.replace("\\", "/").strip()
    if "://" in cleaned:
        cleaned = cleaned.split("://", 1)[1]
    path = Path(cleaned)
    return str(path.with_suffix("")).casefold()


def document_matches(span: GoldSpan, item: RetrievedItem) -> bool:
    """Accept an item when it omits document metadata or refers to the same document."""
    if not span.document_id:
        return True
    if not item.document_id and not item.source_uri:
        return True
    expected_stem = _doc_key(span.document_id)
    expected_rel = _rel_no_ext(span.document_id)
    for field in (item.document_id, item.source_uri):
        if not field:
            continue
        actual_stem = _doc_key(field)
        actual_rel = _rel_no_ext(field)
        if (
            actual_rel == expected_rel
            or actual_rel.endswith("/" + expected_rel)
            or expected_rel.endswith("/" + actual_rel)
            or actual_stem == expected_stem
        ):
            return True
    return False


def find_document(document_id: str, documents: Sequence[CorpusDocument]) -> CorpusDocument | None:
    """Find a corpus document by document_id, relative path, or filename stem."""
    target_rel = _rel_no_ext(document_id)
    target_stem = _doc_key(document_id)
    for doc in documents:
        if target_rel in {_rel_no_ext(doc.document_id), _rel_no_ext(doc.relative_path)}:
            return doc
    for doc in documents:
        if _doc_key(doc.document_id) == target_stem or doc.path.stem.casefold() == target_stem:
            return doc
    return None


def locate_span(content: str, excerpt: str) -> tuple[int, int] | None:
    """Locate an excerpt inside document content, returning exact (start, end) offsets."""
    cleaned = excerpt.strip()
    if not cleaned:
        return None
    exact = content.find(cleaned)
    if exact >= 0:
        return (exact, exact + len(cleaned))

    # Tolerate whitespace differences (newlines vs single spaces) while returning exact offsets.
    tokens = cleaned.split()
    if not tokens:
        return None
    pattern = r"\s+".join(re.escape(token) for token in tokens)
    match = re.search(pattern, content, flags=re.IGNORECASE)
    if match:
        return (match.start(), match.end())
    return None


def resolve_span_text(span: GoldSpan, documents: Sequence[CorpusDocument] = ()) -> str:
    """Return the gold excerpt text directly or by slicing the corpus document."""
    if span.text.strip():
        return span.text.strip()
    if span.start is not None and span.end is not None and documents:
        doc = find_document(span.document_id, documents)
        if doc is not None and span.end <= len(doc.content):
            return doc.content[span.start : span.end].strip()
    return ""


def match_items_to_spans(
    spans: Sequence[tuple[GoldSpan, str]],
    items: Sequence[RetrievedItem],
    *,
    threshold: float = 0.6,
) -> SpanMatchResult:
    """Match an ordered list of retrieved/reranked items against resolved gold spans."""
    valid_spans = [(span, text) for span, text in spans if text.strip()]
    first_rank: list[int | None] = [None] * len(valid_spans)
    item_matches: list[tuple[int, ...]] = []

    for rank, item in enumerate(items, start=1):
        matched: list[int] = []
        for span_idx, (span, gold_text) in enumerate(valid_spans):
            if document_matches(span, item) and span_overlap(gold_text, item.text) >= threshold:
                matched.append(span_idx)
                if first_rank[span_idx] is None:
                    first_rank[span_idx] = rank
        item_matches.append(tuple(matched))

    return SpanMatchResult(
        item_matched_spans=tuple(item_matches),
        span_first_rank=tuple(first_rank),
    )
