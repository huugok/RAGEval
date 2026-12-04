"""Embedding providers behind one typed contract."""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import httpx

_TOKEN = re.compile(r"\w+", re.UNICODE)


@runtime_checkable
class EmbeddingProvider(Protocol):
    name: str
    model: str
    dimension: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def tokenize(text: str) -> list[str]:
    return [match.group(0).casefold() for match in _TOKEN.finditer(text)]


class HashingEmbeddingProvider:
    """Deterministic offline embedding based on signed feature hashing.

    Uses word unigrams, word bigrams and character trigrams with sublinear
    term frequency and L2 normalization. This is a reproducible lexical baseline:
    it captures exact terms and morphology but not true semantic similarity.
    Replace it with a trained model for production-quality retrieval.
    """

    def __init__(self, dimension: int = 384, model: str = "local-hashing-v1") -> None:
        if dimension < 8:
            raise ValueError("dimension must be >= 8")
        self.name = "hashing"
        self.model = model
        self.dimension = dimension

    def _hashed_features(self, text: str) -> dict[int, float]:
        words = tokenize(text)
        features: list[str] = list(words)
        features.extend(f"{a}_{b}" for a, b in itertools.pairwise(words))
        compact = " ".join(words)
        features.extend(compact[i : i + 3] for i in range(max(0, len(compact) - 2)))
        frequencies: dict[int, float] = {}
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimension
            frequencies[bucket] = frequencies.get(bucket, 0.0) + 1.0
        counts: dict[int, float] = {}
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] & 1 else -1.0
            counts[bucket] = sign * (1.0 + math.log(frequencies[bucket]))
        return counts

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimension
            for bucket, value in self._hashed_features(text).items():
                vector[bucket] = value
            norm = math.sqrt(sum(value * value for value in vector))
            vectors.append([value / norm for value in vector] if norm else vector)
        return vectors


class OpenAICompatibleEmbeddingProvider:
    """HTTP adapter for any OpenAI-compatible ``/embeddings`` endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        dimension: int = 0,
        timeout: float = 30.0,
    ) -> None:
        if not base_url or not model:
            raise ValueError("base_url and model are required")
        self.name = "openai-compatible"
        self.model = model
        self.dimension = dimension
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body: dict[str, Any] = {"model": self.model, "input": list(texts)}
        if self.dimension > 0:
            body["dimensions"] = self.dimension
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.base_url}/embeddings",
                headers=headers,
                json=body,
            )
            response.raise_for_status()
            payload = response.json()
        vectors = [item["embedding"] for item in sorted(payload["data"], key=lambda d: d["index"])]
        if len(vectors) != len(texts) or not all(len(v) == len(vectors[0]) for v in vectors):
            raise ValueError("invalid embeddings response shape")
        if self.dimension > 0 and len(vectors[0]) != self.dimension:
            raise ValueError(
                f"embedding dimension mismatch: requested {self.dimension}, got {len(vectors[0])}"
            )
        if not self.dimension:
            self.dimension = len(vectors[0])
        return vectors


class SentenceTransformerEmbeddingProvider:
    """Adapter for locally installed Sentence Transformers models."""

    def __init__(self, model: str, dimension: int = 0) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is an optional dependency; install it explicitly"
            ) from exc
        self.name = "sentence-transformers"
        self.model = model
        self._model = SentenceTransformer(model)
        self.dimension = dimension or int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        )
        result: list[list[float]] = []
        for vector in vectors:
            values = vector.tolist()
            if self.dimension > 0:
                if len(values) < self.dimension:
                    raise ValueError(
                        f"embedding dimension mismatch: requested {self.dimension}, "
                        f"got {len(values)}"
                    )
                if len(values) > self.dimension:
                    values = values[: self.dimension]
                    norm = math.sqrt(sum(x * x for x in values))
                    if norm:
                        values = [x / norm for x in values]
            result.append(values)
        return result


def make_embedding_provider(
    name: str,
    *,
    dimension: int,
    model: str,
    base_url: str = "",
    api_key: str = "",
    model_name: str = "",
) -> EmbeddingProvider:
    if name == "hashing":
        return HashingEmbeddingProvider(dimension, model)
    if name == "sentence-transformers":
        return SentenceTransformerEmbeddingProvider(model_name or model, dimension)
    if name == "openai-compatible":
        return OpenAICompatibleEmbeddingProvider(
            base_url, model_name or model, api_key, dimension
        )
    raise ValueError(f"unknown embedding provider: {name}")
