"""Pure retrieval and answer quality metrics."""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Iterable, Mapping, Sequence

from rageval.domain import Answer
from rageval.indexing.embeddings import tokenize


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if k < 1:
        raise ValueError("k must be >= 1")
    return len(set(retrieved[:k]) & relevant) / k


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved[:k], 1)
        if chunk_id in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def percentile(values: Sequence[float], fraction: float) -> float:
    """Linear-interpolated percentile of values already sorted or not."""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def answer_faithfulness(answer: Answer) -> float:
    """Fraction of cited sentences whose content tokens appear in the citation quote."""
    if answer.abstained or not answer.text:
        return 0.0
    quotes = {citation.chunk_id: citation.quote.casefold() for citation in answer.citations}
    sentences = [
        part.strip() for part in re.split(r"(?<=[.!?。])\s+|\n+", answer.text) if part.strip()
    ]
    if not sentences:
        return 0.0
    supported = 0
    for sentence in sentences:
        markers = re.findall(r"\[([A-Za-z0-9_-]{6,40})\]", sentence)
        quote = " ".join(quotes.get(marker, "") for marker in markers)
        content = re.sub(r"\[[^\]]+\]", "", sentence)
        terms = set(tokenize(content)) - {"la", "el", "los", "las", "de", "por", "que", "un", "una"}
        if not terms or (quote and sum(1 for term in terms if term in quote) / len(terms) >= 0.6):
            supported += 1
    return supported / len(sentences)


def answer_relevance(answer: Answer, expected_facts: Sequence[str]) -> float:
    if not expected_facts or answer.abstained:
        return 0.0
    text = answer.text.casefold()
    return sum(1 for fact in expected_facts if fact.casefold() in text) / len(expected_facts)


def citation_correctness(answer: Answer, relevant_chunk_ids: set[str]) -> float:
    if not answer.citations:
        return 0.0
    return sum(
        1 for citation in answer.citations if citation.chunk_id in relevant_chunk_ids
    ) / len(answer.citations)


def summarize(values: Iterable[Mapping[str, float]]) -> dict[str, float]:
    rows = list(values)
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: mean([float(row[key]) for row in rows]) for key in keys}
