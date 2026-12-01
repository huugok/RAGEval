"""Reranker contract."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from rageval.domain import Evidence, SearchHit


@runtime_checkable
class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: Sequence[SearchHit], top_n: int) -> list[Evidence]: ...
