"""Tests for pure retrieval and reranking metrics."""

from __future__ import annotations

import math

import pytest

from rageval.metrics import (
    full_coverage_at_k,
    hit_rate_at_k,
    mrr,
    ndcg_at_k,
    percentile,
    precision_at_k,
    span_recall_at_k,
)
from rageval.models import GoldSpan
from rageval.relevance import SpanMatchResult


def test_single_span_metrics_exact_values() -> None:
    spans = [GoldSpan(document_id="policy", text="agua hasta 1000 EUR")]
    match = SpanMatchResult(
        item_matched_spans=((), (0,), ()),
        span_first_rank=(2,),
    )
    assert span_recall_at_k(match, 1) == 0.0
    assert span_recall_at_k(match, 2) == 1.0
    assert hit_rate_at_k(match, 1) == 0.0
    assert hit_rate_at_k(match, 2) == 1.0
    assert full_coverage_at_k(match, 2) == 1.0
    assert mrr(match) == 0.5
    assert precision_at_k(match, 2) == 0.5
    assert ndcg_at_k(match, spans, 2) == pytest.approx(1.0 / math.log2(3))


def test_multi_span_recall_penalizes_missing_spans() -> None:
    spans = [
        GoldSpan(document_id="doc_a", text="first required excerpt"),
        GoldSpan(document_id="doc_b", text="second required excerpt"),
    ]
    # Only span 0 retrieved (twice, via overlapping chunks).
    match = SpanMatchResult(
        item_matched_spans=((0,), (0,), ()),
        span_first_rank=(1, None),
    )
    assert span_recall_at_k(match, 3) == 0.5
    assert hit_rate_at_k(match, 3) == 1.0
    assert full_coverage_at_k(match, 3) == 0.0
    # Duplicate chunk at rank 2 must NOT inflate nDCG above finding 1 of 2 distinct-doc spans.
    expected_ndcg = 1.0 / (1.0 + 1.0 / math.log2(3))
    assert ndcg_at_k(match, spans, 3) == pytest.approx(expected_ndcg)


def test_doc_aware_ndcg_rewards_same_doc_co_location_and_distinct_docs_fairly() -> None:
    same_doc = [
        GoldSpan(document_id="policy", text="span a"),
        GoldSpan(document_id="policy", text="span b"),
    ]
    # One chunk at rank 1 covers BOTH spans in the same doc -> perfect 1.0.
    co_located = SpanMatchResult(item_matched_spans=((0, 1),), span_first_rank=(1, 1))
    assert ndcg_at_k(co_located, same_doc, 5) == pytest.approx(1.0)

    diff_docs = [
        GoldSpan(document_id="doc_a", text="span a"),
        GoldSpan(document_id="doc_b", text="span b"),
    ]
    # Distinct docs found at ranks 1 and 2 -> perfect 1.0.
    two_ranks = SpanMatchResult(item_matched_spans=((0,), (1,)), span_first_rank=(1, 2))
    assert ndcg_at_k(two_ranks, diff_docs, 5) == pytest.approx(1.0)


def test_percentile_interpolation() -> None:
    assert percentile([10.0, 20.0, 30.0, 40.0], 0.5) == pytest.approx(25.0)
    assert percentile([10.0], 0.95) == 10.0
    assert percentile([], 0.95) == 0.0
