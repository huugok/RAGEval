"""Pure retrieval and reranking metrics over chunking-independent span matches."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Sequence

from rageval.models import GoldSpan
from rageval.relevance import SpanMatchResult


def span_recall_at_k(match: SpanMatchResult, k: int) -> float:
    """Fraction of a case's gold spans covered by at least one chunk in top-K."""
    total = len(match.span_first_rank)
    if total == 0:
        return 0.0
    covered = sum(1 for rank in match.span_first_rank if rank is not None and rank <= k)
    return covered / total


def hit_rate_at_k(match: SpanMatchResult, k: int) -> float:
    """1.0 if at least one gold span is covered in top-K, else 0.0."""
    return 1.0 if any(rank is not None and rank <= k for rank in match.span_first_rank) else 0.0


def full_coverage_at_k(match: SpanMatchResult, k: int) -> float:
    """1.0 if every gold span for the question is covered in top-K, else 0.0."""
    if not match.span_first_rank:
        return 0.0
    return 1.0 if all(rank is not None and rank <= k for rank in match.span_first_rank) else 0.0


def mrr(match: SpanMatchResult) -> float:
    """Reciprocal rank of the first retrieved chunk covering any gold span."""
    first = match.first_hit_rank
    return 1.0 / first if first is not None else 0.0


def precision_at_k(match: SpanMatchResult, k: int) -> float:
    """Fraction of the top-K slots whose chunk covers at least one gold span."""
    if k < 1:
        raise ValueError("k must be >= 1")
    top_k = match.item_matched_spans[:k]
    hits = sum(1 for spans in top_k if spans)
    return hits / k


def ndcg_at_k(
    match: SpanMatchResult,
    spans: Sequence[GoldSpan],
    k: int,
) -> float:
    """Document-aware span-discovery nDCG@K bounded strictly in [0.0, 1.0].

    Each gold span earns discount ``1 / log2(rank + 1)`` at the rank of the FIRST
    chunk that covers it (preventing duplicate chunks from inflating the score).
    The ideal DCG accounts for the fact that spans in the same document can be
    co-located in a single chunk, while spans in distinct documents require
    distinct ranks.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if not match.span_first_rank or not spans:
        return 0.0

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in match.span_first_rank
        if rank is not None and rank <= k
    )

    matched_spans = spans[: len(match.span_first_rank)]
    doc_counts = Counter(span.document_id.casefold() for span in matched_spans)
    ideal_groups = sorted(doc_counts.values(), reverse=True)[:k]
    idcg = sum(count / math.log2(rank + 1) for rank, count in enumerate(ideal_groups, start=1))
    if idcg <= 0.0:
        return 0.0
    return min(1.0, dcg / idcg)


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def percentile(values: Sequence[float], fraction: float) -> float:
    """Linear-interpolated percentile over a non-empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)
