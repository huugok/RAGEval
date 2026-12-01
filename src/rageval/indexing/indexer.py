"""Incremental indexing orchestration."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from pydantic import BaseModel

from rageval.indexing.embeddings import EmbeddingProvider
from rageval.indexing.store import BaseIndexStore
from rageval.logging import get_logger

logger = get_logger(__name__)


class IndexingStats(BaseModel):
    embedded: int
    removed: int
    total_chunks: int


class Indexer:
    """Embeds only new chunks and rebuilds derived indexes in place."""

    def __init__(
        self,
        store: BaseIndexStore,
        provider: EmbeddingProvider,
        batch_size: int = 64,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.store = store
        self.provider = provider
        self.batch_size = batch_size

    @staticmethod
    def _batches(items: Sequence[str], size: int) -> list[Sequence[str]]:
        return [items[i : i + size] for i in range(0, len(items), size)]

    def sync(self) -> IndexingStats:
        target_ids = set(self.store.chunks)
        stale = set(self.store.embeddings) - target_ids
        for chunk_id in stale:
            del self.store.embeddings[chunk_id]

        missing = sorted(target_ids - set(self.store.embeddings))
        for batch in self._batches(missing, self.batch_size):
            texts = [self.store.chunks[chunk_id].text for chunk_id in batch]
            vectors = self.provider.embed(texts)
            if len(vectors) != len(batch):
                raise ValueError("embedding provider returned the wrong number of vectors")
            for chunk_id, vector in zip(batch, vectors, strict=True):
                if len(vector) != self.provider.dimension:
                    raise ValueError(
                        f"embedding dimension mismatch: expected {self.provider.dimension}, "
                        f"got {len(vector)} for {chunk_id}"
                    )
                self.store.embeddings[chunk_id] = vector

        self.store.rebuild_indexes()
        stats = IndexingStats(
            embedded=len(missing), removed=len(stale), total_chunks=len(self.store.chunks)
        )
        if missing or stale:
            logger.info(
                "index synchronized",
                embedded=stats.embedded,
                removed=stats.removed,
                total=stats.total_chunks,
            )
        return stats

    async def async_sync(self) -> IndexingStats:
        """Run blocking embedding work in a worker thread."""
        return await asyncio.to_thread(self.sync)

    def save(self) -> None:
        self.store.save()
