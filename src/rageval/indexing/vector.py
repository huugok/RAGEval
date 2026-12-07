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
        self.chunks: Mapping[str, Chunk] = {}
        self.documents: Mapping[str, Document] = {}
        self._matrix: np.ndarray | None = None

    def rebuild(
        self,
        embeddings: Mapping[str, Sequence[float]],
        chunks: Mapping[str, Chunk],
        documents: Mapping[str, Document],
    ) -> None:
        self.ids = []
        raw_vectors: list[Sequence[float]] = []
        for chunk_id, vector in embeddings.items():
            if chunk_id not in chunks:
                continue
            if len(vector) != self.dimension:
                raise ValueError(
                    f"embedding dimension mismatch for {chunk_id}: "
                    f"expected {self.dimension}, got {len(vector)}"
                )
            self.ids.append(chunk_id)
            raw_vectors.append(vector)
        if raw_vectors:
            matrix = np.asarray(raw_vectors, dtype=np.float64)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            safe_norms = np.where(norms > 0.0, norms, 1.0)
            self._matrix = np.where(norms > 0.0, matrix / safe_norms, matrix)
        else:
            self._matrix = None
        self.chunks = chunks
        self.documents = documents

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int,
        filters: QueryFilters | None = None,
    ) -> list[tuple[str, float]]:
        if self._matrix is None or not self.ids or top_k <= 0:
            return []
        query = normalize(query_vector)
        if query.shape[0] != self.dimension:
            raise ValueError(
                f"query dimension mismatch: expected {self.dimension}, got {query.shape[0]}"
            )
        scores = self._matrix @ query
        ids = self.ids

        if filters is None or filters.is_empty:
            n = len(ids)
            if n > top_k * 2 and bool(np.all(np.isfinite(scores))):
                part_idx = np.argpartition(scores, -top_k)[-top_k:]
                min_top = float(scores[part_idx].min())
                cand_idx = np.flatnonzero(scores >= min_top - 1e-12)
                results = [(ids[int(i)], float(scores[int(i)])) for i in cand_idx]
            else:
                results = [
                    (ids[i], float(score))
                    for i, score in enumerate(scores.tolist())
                    if math.isfinite(score)
                ]
            results.sort(key=lambda item: (-item[1], item[0]))
            return results[:top_k]

        chunks = self.chunks
        documents = self.documents
        filtered_results: list[tuple[str, float]] = []
        for i, score in enumerate(scores.tolist()):
            if not math.isfinite(score):
                continue
            chunk_id = ids[i]
            chunk = chunks[chunk_id]
            if filters.matches(chunk, documents.get(chunk.document_id)):
                filtered_results.append((chunk_id, float(score)))
        filtered_results.sort(key=lambda item: (-item[1], item[0]))
        return filtered_results[:top_k]
