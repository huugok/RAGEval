"""Indexing package."""

from rageval.indexing.embeddings import (
    EmbeddingProvider,
    HashingEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
    make_embedding_provider,
)
from rageval.indexing.indexer import Indexer, IndexingStats
from rageval.indexing.lexical import LexicalIndex
from rageval.indexing.postgres import PostgresIndexStore
from rageval.indexing.store import (
    BaseIndexStore,
    IndexSnapshot,
    JsonIndexStore,
    MemoryIndexStore,
    check_manifest,
    make_store,
)
from rageval.indexing.vector import VectorIndex, normalize

__all__ = [
    "BaseIndexStore",
    "EmbeddingProvider",
    "HashingEmbeddingProvider",
    "IndexSnapshot",
    "Indexer",
    "IndexingStats",
    "JsonIndexStore",
    "LexicalIndex",
    "MemoryIndexStore",
    "OpenAICompatibleEmbeddingProvider",
    "PostgresIndexStore",
    "VectorIndex",
    "check_manifest",
    "make_embedding_provider",
    "make_store",
    "normalize",
]
