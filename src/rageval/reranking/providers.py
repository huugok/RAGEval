"""Reranking providers: deterministic local scoring and Cohere HTTP adapter."""

from __future__ import annotations

from collections.abc import Sequence

import httpx

from rageval.domain import Evidence, SearchHit
from rageval.indexing.embeddings import tokenize
from rageval.reranking.base import Reranker

_STOPWORDS = frozenset(
    {
        "el", "la", "los", "las", "de", "del", "por", "para", "que", "es",
        "un", "una", "y", "o", "en", "al", "se", "su", "sus", "a", "lo", "cual",
        "cuál", "cuanto", "cuánto", "qué", "the", "is", "of", "to", "and", "for",
        "with", "what", "how", "when", "who",
    }
)


def _to_evidence(hits: Sequence[SearchHit], scores: Sequence[float]) -> list[Evidence]:
    evidence = [
        Evidence(hit=hit, rerank_score=float(score))
        for hit, score in zip(hits, scores, strict=True)
    ]
    return sorted(evidence, key=lambda item: (-item.rerank_score, item.hit.chunk.id))


class LexicalReranker:
    """Deterministic reranker scoring query-term coverage and phrase matches."""

    name = "lexical"

    def rerank(self, query: str, hits: Sequence[SearchHit], top_n: int) -> list[Evidence]:
        query_terms = [term for term in tokenize(query) if term not in _STOPWORDS]
        if not query_terms:
            return [Evidence(hit=hit, rerank_score=0.0) for hit in hits[:top_n]]
        unique_terms = set(query_terms)
        query_phrase = " ".join(query_terms)
        maximum = max((abs(hit.score) for hit in hits), default=0.0)
        scores: list[float] = []
        for hit in hits:
            text_terms = set(tokenize(hit.chunk.text))
            coverage = len(unique_terms & text_terms) / len(unique_terms)
            text_phrase = " ".join(tokenize(hit.chunk.text))
            phrase_bonus = 0.15 if query_phrase in text_phrase else 0.0
            section_bonus = 0.05 * any(
                query_phrase in " ".join(tokenize(part)) for part in hit.chunk.section_path
            )
            retrieval_bonus = 0.1 * max(0.0, hit.score) / maximum if maximum > 0 else 0.0
            scores.append(
                min(1.0, 0.75 * coverage + phrase_bonus + section_bonus + retrieval_bonus)
            )
        return _to_evidence(hits, scores)[:top_n]


class NoopReranker:
    """Keeps retrieval order (used for ablation benchmarks)."""

    name = "none"

    def rerank(self, query: str, hits: Sequence[SearchHit], top_n: int) -> list[Evidence]:
        del query
        maximum = max((hit.score for hit in hits), default=1.0) or 1.0
        return [
            Evidence(hit=hit, rerank_score=hit.score / maximum) for hit in hits[:top_n]
        ]


class CohereReranker:
    """HTTP adapter for Cohere's v2 rerank endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str = "rerank-v3.5",
        base_url: str = "https://api.cohere.com",
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("Cohere reranking requires an API key")
        self.name = "cohere"
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def rerank(self, query: str, hits: Sequence[SearchHit], top_n: int) -> list[Evidence]:
        if not hits:
            return []
        documents = [hit.chunk.text for hit in hits]
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.base_url}/v2/rerank",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "query": query,
                    "documents": documents,
                    "top_n": min(top_n, len(documents)),
                },
            )
            response.raise_for_status()
            results = response.json()["results"]
        ranked = sorted(results, key=lambda item: item["index"])
        selected = [hits[int(item["index"])] for item in ranked]
        scores = [float(item["relevance_score"]) for item in ranked]
        return _to_evidence(selected, scores)


def make_reranker(
    name: str,
    *,
    api_key: str = "",
    model: str = "",
    base_url: str = "",
) -> Reranker:
    if name == "lexical":
        return LexicalReranker()
    if name == "none":
        return NoopReranker()
    if name == "cohere":
        return CohereReranker(api_key, model or "rerank-v3.5", base_url or "https://api.cohere.com")
    raise ValueError(f"unknown reranker: {name}")
