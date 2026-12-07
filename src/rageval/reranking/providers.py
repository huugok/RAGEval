"""Reranking providers: deterministic local scoring and Cohere HTTP adapter."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import httpx

from rageval.domain import Evidence, SearchHit
from rageval.indexing.embeddings import tokenize
from rageval.reranking.base import Reranker

_STOPWORDS = frozenset(
    {
        "el",
        "la",
        "los",
        "las",
        "de",
        "del",
        "por",
        "para",
        "que",
        "es",
        "un",
        "una",
        "y",
        "o",
        "en",
        "al",
        "se",
        "su",
        "sus",
        "a",
        "lo",
        "cual",
        "cuál",
        "cuanto",
        "cuánto",
        "qué",
        "the",
        "is",
        "of",
        "to",
        "and",
        "for",
        "with",
        "what",
        "how",
        "when",
        "who",
    }
)


def _to_evidence(hits: Sequence[SearchHit], scores: Sequence[float]) -> list[Evidence]:
    evidence = [
        Evidence(hit=hit, rerank_score=float(score))
        for hit, score in zip(hits, scores, strict=True)
    ]
    return sorted(evidence, key=lambda item: (-item.rerank_score, item.hit.chunk.id))


@lru_cache(maxsize=4096)
def _chunk_lexical_features(
    text: str, section_path: tuple[str, ...]
) -> tuple[frozenset[str], str, tuple[str, ...]]:
    text_tokens = tokenize(text)
    section_phrases = tuple(" ".join(tokenize(part)) for part in section_path)
    return frozenset(text_tokens), " ".join(text_tokens), section_phrases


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
            text_terms, text_phrase, section_phrases = _chunk_lexical_features(
                hit.chunk.text, hit.chunk.section_path
            )
            coverage = len(unique_terms & text_terms) / len(unique_terms)
            phrase_bonus = 0.15 if query_phrase in text_phrase else 0.0
            section_bonus = 0.05 * any(query_phrase in part for part in section_phrases)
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
        return [Evidence(hit=hit, rerank_score=hit.score / maximum) for hit in hits[:top_n]]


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


class CrossEncoderReranker:
    """Local cross-encoder scoring of (query, passage) pairs.

    The optional dependency is imported lazily so the rest of the platform
    keeps working without it. A model can be injected for offline tests.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        model: Any | None = None,
    ) -> None:
        if model is None:
            try:
                from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError("cross_encoder reranking requires sentence-transformers") from exc
            model = CrossEncoder(model_name)
        self.name = "cross_encoder"
        self.model = model

    def rerank(self, query: str, hits: Sequence[SearchHit], top_n: int) -> list[Evidence]:
        if not hits:
            return []
        pairs = [(query, hit.chunk.text) for hit in hits]
        raw = self.model.predict(pairs)
        scores = [1.0 / (1.0 + math.exp(-float(value))) for value in raw]
        return _to_evidence(hits, scores)[:top_n]


class HttpReranker:
    """Generic HTTP reranker compatible with the Cohere-style schema.

    Accepts ``results`` with ``index`` and ``relevance_score``/``score``, a
    parallel ``scores`` array, or a bare array of scores. An injected client
    makes the adapter testable without a live service.
    """

    def __init__(
        self,
        base_url: str,
        model: str = "",
        api_key: str = "",
        timeout: float = 30.0,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("http reranking requires a base_url")
        self.name = "http"
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.client = client

    def rerank(self, query: str, hits: Sequence[SearchHit], top_n: int) -> list[Evidence]:
        if not hits:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "query": query,
            "documents": [hit.chunk.text for hit in hits],
            "top_n": min(top_n, len(hits)),
        }
        if self.client is not None:
            response = self.client.post(self.base_url, headers=headers, json=payload)
        else:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(self.base_url, headers=headers, json=payload)
        response.raise_for_status()
        data: Any = response.json()
        indices: list[int]
        scores: list[float]
        if isinstance(data, dict) and isinstance(data.get("results"), list):
            results = data["results"]
            indices = [int(item["index"]) for item in results]
            scores = [
                float(item.get("relevance_score", item.get("score", 0.0))) for item in results
            ]
        elif isinstance(data, dict) and isinstance(data.get("scores"), list):
            indices = list(range(len(data["scores"])))
            scores = [float(value) for value in data["scores"]]
        elif isinstance(data, list) and all(isinstance(item, dict) for item in data):
            indices = [int(item["index"]) for item in data]
            scores = [float(item.get("relevance_score", item.get("score", 0.0))) for item in data]
        elif isinstance(data, list):
            indices = list(range(len(data)))
            scores = [float(value) for value in data]
        else:
            raise ValueError("unsupported rerank response format")
        selected = [hits[index] for index in indices]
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
    if name in {"cross_encoder", "cross-encoder"}:
        return CrossEncoderReranker(model or "cross-encoder/ms-marco-MiniLM-L-6-v2")
    if name == "http":
        return HttpReranker(base_url, model=model, api_key=api_key)
    raise ValueError(f"unknown reranker: {name}")
