"""BM25 lexical index with metadata-aware filtering."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from rageval.domain import Chunk, Document, QueryFilters
from rageval.indexing.embeddings import tokenize


class LexicalIndex:
    """Classic BM25 over chunks, rebuilt deterministically from source chunks."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: dict[str, Chunk] = {}
        self.documents: dict[str, Document] = {}
        self.term_postings: dict[str, dict[str, int]] = {}
        self.lengths: dict[str, int] = {}
        self.avg_length = 0.0
        self._idf: dict[str, float] = {}
        self._doc_norm: dict[str, float] = {}
        self._chunk_ids: list[str] = []
        self._np_postings: dict[str, tuple[NDArray[np.intp], NDArray[np.float64]]] = {}

    def rebuild(self, chunks: Iterable[Chunk], documents: dict[str, Document]) -> None:
        self.chunks = {chunk.id: chunk for chunk in chunks}
        self.documents = documents
        self.term_postings = {}
        self.lengths = {}
        self._chunk_ids = list(self.chunks)
        chunk_to_idx = {chunk_id: idx for idx, chunk_id in enumerate(self._chunk_ids)}

        for chunk_id, chunk in self.chunks.items():
            tokens = tokenize(f"{chunk.text} {' '.join(chunk.section_path)}")
            self.lengths[chunk_id] = len(tokens)
            for term, count in Counter(tokens).items():
                self.term_postings.setdefault(term, {})[chunk_id] = count

        total = sum(self.lengths.values())
        self.avg_length = total / len(self.lengths) if self.lengths else 0.0
        n_chunks = len(self.chunks)
        self._idf = {
            term: 1.0
            + math.log(
                (n_chunks - len(posting) + 0.5) / (len(posting) + 0.5) + 1.0
            )
            for term, posting in self.term_postings.items()
        }
        if self.avg_length:
            k1 = self.k1
            k1_plus_1 = k1 + 1.0
            one_minus_b = 1.0 - self.b
            b_over_avg = self.b / self.avg_length
            self._doc_norm = {
                chunk_id: k1 * (one_minus_b + b_over_avg * length)
                for chunk_id, length in self.lengths.items()
            }
            doc_norm = self._doc_norm
            self._np_postings = {}
            for term, posting in self.term_postings.items():
                idf_k1 = self._idf[term] * k1_plus_1
                indices = np.fromiter(
                    (chunk_to_idx[cid] for cid in posting),
                    dtype=np.intp,
                    count=len(posting),
                )
                contribs = np.fromiter(
                    (idf_k1 * freq / (freq + doc_norm[cid]) for cid, freq in posting.items()),
                    dtype=np.float64,
                    count=len(posting),
                )
                self._np_postings[term] = (indices, contribs)
        else:
            self._doc_norm = {}
            self._np_postings = {}

    def score(self, query: str, chunk_id: str) -> float:
        terms = Counter(tokenize(query))
        if not terms or not self.avg_length:
            return 0.0
        denominator_base = self._doc_norm[chunk_id]
        k1_plus_1 = self.k1 + 1.0
        score = 0.0
        for term, query_count in terms.items():
            posting = self.term_postings.get(term)
            if not posting:
                continue
            frequency = posting.get(chunk_id, 0)
            if not frequency:
                continue
            idf = self._idf[term]
            score += (
                query_count * idf * frequency * k1_plus_1 / (frequency + denominator_base)
            )
        return score

    def search(
        self, query: str, top_k: int, filters: QueryFilters | None = None
    ) -> list[tuple[str, float]]:
        n_chunks = len(self._chunk_ids)
        if not n_chunks or top_k <= 0 or not self.avg_length:
            return []
        terms = Counter(tokenize(query))
        if not terms:
            return []

        scores = np.zeros(n_chunks, dtype=np.float64)
        np_postings = self._np_postings
        any_hit = False
        for term, query_count in terms.items():
            entry = np_postings.get(term)
            if entry is None:
                continue
            indices, contribs = entry
            any_hit = True
            if query_count == 1:
                scores[indices] += contribs
            else:
                scores[indices] += query_count * contribs

        if not any_hit:
            return []

        chunk_ids = self._chunk_ids
        if filters is not None and not filters.is_empty:
            chunks = self.chunks
            documents = self.documents
            pos_indices = np.flatnonzero(scores > 0.0)
            results = [
                (chunk_ids[int(i)], float(scores[int(i)]))
                for i in pos_indices
                if filters.matches(
                    chunks[chunk_ids[int(i)]],
                    documents.get(chunks[chunk_ids[int(i)]].document_id),
                )
            ]
            results.sort(key=lambda item: (-item[1], item[0]))
            return results[:top_k]

        pos_indices = np.flatnonzero(scores > 0.0)
        if pos_indices.size == 0:
            return []
        if pos_indices.size > top_k * 2:
            pos_scores = scores[pos_indices]
            part = np.argpartition(pos_scores, -top_k)[-top_k:]
            min_top = float(pos_scores[part].min())
            cand_indices = pos_indices[pos_scores >= min_top - 1e-12]
        else:
            cand_indices = pos_indices
        results = [(chunk_ids[int(i)], float(scores[int(i)])) for i in cand_indices]
        results.sort(key=lambda item: (-item[1], item[0]))
        return results[:top_k]
