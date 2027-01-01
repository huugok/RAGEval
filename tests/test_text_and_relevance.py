"""Tests for text normalization and chunking-independent span relevance."""

from __future__ import annotations

from rageval.models import GoldSpan, RetrievedItem
from rageval.relevance import (
    document_matches,
    locate_span,
    match_items_to_spans,
    span_overlap,
)
from rageval.text import normalize_text


def test_normalize_text_handles_accents_currency_and_units() -> None:
    assert normalize_text("Hasta 1.000 € por daños en 15 días") == (
        "hasta 1000 eur por danos en 15 day"
    )
    assert normalize_text("1000 EUR") == normalize_text("1.000 euros")
    assert normalize_text("$500 dollars in 2 semanas") == "usd 500 usd in 2 week"


def test_span_overlap_chunking_independent_and_guards_tiny_matches() -> None:
    gold = "La póliza cubre daños por agua hasta 1000 EUR."
    big_chunk = (
        "## Coberturas\nLa póliza cubre daños por agua hasta 1.000 €. "
        "También cubre incendio hasta 50.000 €."
    )
    assert span_overlap(gold, big_chunk) == 1.0
    # Single common word must not trigger a false positive.
    assert span_overlap("el seguro de hogar", "el contrato") == 0.0


def test_document_matches_accepts_missing_metadata_and_relative_paths() -> None:
    span = GoldSpan(document_id="guides/policy", text="daños por agua hasta 1000 EUR")
    assert document_matches(span, RetrievedItem(text="x"))
    assert document_matches(span, RetrievedItem(text="x", document_id="policy"))
    assert document_matches(
        span, RetrievedItem(text="x", source_uri="file:///docs/guides/policy.md")
    )
    assert not document_matches(span, RetrievedItem(text="x", document_id="expenses"))


def test_locate_span_finds_exact_and_whitespace_variants() -> None:
    content = "# Título\n\nLa póliza cubre\ndaños por agua hasta 1000 EUR."
    found = locate_span(content, "La póliza cubre daños por agua hasta 1000 EUR.")
    assert found is not None
    start, end = found
    assert content[start:end] == "La póliza cubre\ndaños por agua hasta 1000 EUR."
    assert locate_span(content, "texto inexistente") is None


def test_match_items_to_spans_tracks_first_rank_per_span() -> None:
    s0 = GoldSpan(document_id="policy", text="No cubre daños causados por negligencia.")
    s1 = GoldSpan(document_id="policy", text="El límite total anual es 60000 EUR.")
    items = [
        RetrievedItem(text="Texto irrelevante sobre viajes.", document_id="expenses"),
        RetrievedItem(text="No cubre daños causados por negligencia.", document_id="policy"),
        RetrievedItem(
            text="No cubre daños causados por negligencia. Tampoco desgaste.",
            document_id="policy",
        ),
        RetrievedItem(text="El límite total anual es 60000 EUR.", document_id="policy"),
    ]
    result = match_items_to_spans([(s0, s0.text), (s1, s1.text)], items, threshold=0.6)
    assert result.span_first_rank == (2, 4)
    assert result.first_hit_rank == 2
    assert result.matched_chunk_indices == [1, 2, 3]
