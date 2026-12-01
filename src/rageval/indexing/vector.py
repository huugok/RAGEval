"""Brute-force cosine vector index over embedded chunks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from rageval.domain import Chunk, Document, QueryFilters


def normalize(vector: Sequence[float]) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(array))
    return array / norm if norm else array


class VectorIndex:
    """Exact cosine search; deterministic and sufficient for local corpora."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.ids: list[str] = []
        self._matrix: np.ndarray | None = None
        self._chunks: Mapping[str, Chunk] = {}
        self._documents: Mapping[str, Document] = {}

    def rebuild(
        self,
        embeddings: Mapping[str, Sequence[float]],
        chunks: Mapping[str, Chunk],
        documents: Mapping[str, Document],
    ) -> None:
        self.ids = []
        vectors: list[np.ndarray] = []
        for chunk_id, vector in embeddings.items():
            if chunk_id not in chunks:
                continue
            if len(vector) != self.dimension:
                raise ValueError(
                    f"embedding dimension mismatch for {chunk_id}: "
                    f"expected {self.dimension}, got {len(vector)}"
                )
            self.ids.append(chunk_id)
            vectors.append(normalize(vector))
        self._matrix = np.stack(vectors) if vectors else None
        self._chunks = chunks
        self._documents = documents

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int,
        filters: QueryFilters | None = None,
    ) -> list[tuple[str, float]]:
        if self._matrix is None or not self.ids:
            return []
        query = normalize(query_vector)
        if query.shape[0] != self.dimension:
            raise ValueError(
                f"query dimension mismatch: expected {self.dimension}, got {query.shape[0]}"
            )
        scores = self._matrix @ query
        filters = filters or QueryFilters()
        results: list[tuple[str, float]] = []
        for chunk_id, score in zip(self.ids, scores, strict=True):
            chunk = self._chunks[chunk_id]
            if filters.matches(chunk, self._documents.get(chunk.document_id)):
                value = float(score)
                if math.isfinite(value):
                    results.append((chunk_id, value))
        results.sort(key=lambda item: (-item[1], item[0]))
        return results[:top_k]
