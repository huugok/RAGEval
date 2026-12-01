"""RAG system adapters."""

from rageval.platform.adapters.base import GeneratedOutput, RAGSystemAdapter, RetrievedItem
from rageval.platform.adapters.factory import make_adapter
from rageval.platform.adapters.http import HTTPSystemAdapter
from rageval.platform.adapters.local import LocalSystemAdapter

__all__ = [
    "GeneratedOutput",
    "HTTPSystemAdapter",
    "LocalSystemAdapter",
    "RAGSystemAdapter",
    "RetrievedItem",
    "make_adapter",
]
