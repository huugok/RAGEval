"""BM25 lexical index with metadata-aware filtering."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable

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

    def rebuild(self, chunks: Iterable[Chunk], documents: dict[str, Document]) -> None:
        self.chunks = {chunk.id: chunk for chunk in chunks}
        self.documents = documents
        self.term_postings = {}
        self.lengths = {}
        for chunk_id, chunk in self.chunks.items():
            tokens = tokenize(f"{chunk.text} {' '.join(chunk.section_path)}")
            self.lengths[chunk_id] = len(tokens)
            for term, count in Counter(tokens).items():
                self.term_postings.setdefault(term, {})[chunk_id] = count
        total = sum(self.lengths.values())
        self.avg_length = total / len(self.lengths) if self.lengths else 0.0

    def score(self, query: str, chunk_id: str) -> float:
        terms = Counter(tokenize(query))
        if not terms or not self.avg_length:
            return 0.0
        length = self.lengths[chunk_id]
        score = 0.0
        for term, query_count in terms.items():
            posting = self.term_postings.get(term)
            if not posting:
                continue
            frequency = posting.get(chunk_id, 0)
            if not frequency:
                continue
            document_frequency = len(posting)
            idf = 1.0 + math.log(
                (len(self.chunks) - document_frequency + 0.5) / (document_frequency + 0.5) + 1.0
            )
            denominator = frequency + self.k1 * (
                1.0 - self.b + self.b * length / self.avg_length
            )
            score += query_count * idf * frequency * (self.k1 + 1.0) / denominator
        return score

    def search(
        self, query: str, top_k: int, filters: QueryFilters | None = None
    ) -> list[tuple[str, float]]:
        if not self.chunks or not tokenize(query):
            return []
        filters = filters or QueryFilters()
        scores = [
            (chunk_id, self.score(query, chunk_id))
            for chunk_id, chunk in self.chunks.items()
            if filters.matches(chunk, self.documents.get(chunk.document_id))
        ]
        scores = [(chunk_id, score) for chunk_id, score in scores if score > 0.0]
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]
