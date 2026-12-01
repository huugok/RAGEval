"""Context selection: diversify evidence and respect the context budget."""

from __future__ import annotations

from collections.abc import Sequence

from rageval.domain import Evidence
from rageval.indexing.embeddings import tokenize


def _similar(a: str, b: str) -> float:
    first, second = set(tokenize(a)), set(tokenize(b))
    union = first | second
    return len(first & second) / len(union) if union else 0.0


class ContextSelector:
    """Greedy selection with per-document diversity and a character budget."""

    def __init__(self, max_chars: int, max_per_document: int = 2) -> None:
        if max_chars < 1 or max_per_document < 1:
            raise ValueError("max_chars and max_per_document must be >= 1")
        self.max_chars = max_chars
        self.max_per_document = max_per_document

    def select(self, evidence: Sequence[Evidence]) -> list[Evidence]:
        selected: list[Evidence] = []
        counts: dict[str, int] = {}
        used = 0
        for item in evidence:
            document_id = item.hit.chunk.document_id
            if counts.get(document_id, 0) >= self.max_per_document:
                continue
            excerpt = item.excerpt.strip()
            if not excerpt:
                continue
            if any(_similar(excerpt, prior.hit.chunk.text) >= 0.8 for prior in selected):
                continue
            if used + len(excerpt) > self.max_chars:
                if not selected:
                    truncated = excerpt[: self.max_chars].rstrip() + "…"
                    selected.append(item.model_copy(update={"excerpt": truncated}))
                break
            selected.append(item)
            counts[document_id] = counts.get(document_id, 0) + 1
            used += len(excerpt)
        return selected
