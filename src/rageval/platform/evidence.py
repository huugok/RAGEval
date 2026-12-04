"""Shared retrieval evidence for fair model comparisons."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rageval.platform.adapters import RetrievedItem
from rageval.platform.errors import ValidationError as PlatformValidationError
from rageval.platform.models import digest
from rageval.platform.registry import atomic_write, read_json

try:
    _fcntl: Any = __import__("fcntl")
except ImportError:  # Windows uses msvcrt below.
    _fcntl = None


class EvidenceCache:
    """Persists retrieval results so candidate LLMs see identical evidence."""

    def __init__(self, root: Path) -> None:
        self.directory = root / "evidence"

    @staticmethod
    def key(config: Any, case_id: str, retrieval_version: str = "") -> str:
        payload = {
            "dataset_checksum": config.dataset_checksum,
            "case_id": case_id,
            "top_k": config.top_k,
            "retrieval_mode": config.retrieval_mode,
            "reranker": config.reranker,
            "reranker_model": config.models.reranker.fingerprint,
            "alpha": config.alpha,
            "min_rerank_score": config.min_rerank_score,
            "embedding_model": config.models.embedding.fingerprint,
            "filters": config.filters,
            "code_revision": config.git_sha or config.code_version,
            # With no explicit retrieval system the first run fixes the
            # evidence for this dataset and retrieval configuration.
            "system": config.retrieval_system_id or "default",
            "retrieval_version": retrieval_version,
        }
        return digest(json.dumps(payload, sort_keys=True, ensure_ascii=False))[:20]

    @contextmanager
    def lock(self, key: str) -> Iterator[None]:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{key}.lock"
        with path.open("a+b") as handle:
            if _fcntl is not None:
                _fcntl.flock(handle.fileno(), _fcntl.LOCK_EX)
            else:
                msvcrt: Any = __import__("msvcrt")

                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                if _fcntl is not None:
                    _fcntl.flock(handle.fileno(), _fcntl.LOCK_UN)
                else:
                    msvcrt_unlock: Any = __import__("msvcrt")

                    handle.seek(0)
                    msvcrt_unlock.locking(
                        handle.fileno(), msvcrt_unlock.LK_UNLCK, 1
                    )

    def path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> list[RetrievedItem] | None:
        path = self.path(key)
        if not path.is_file():
            return None
        try:
            payload = read_json(path)
            rows = payload.get("items", [])
            return [
                RetrievedItem(
                    chunk_id=row["chunk_id"],
                    text=row["text"],
                    score=float(row["score"]),
                    document_id=row["document_id"],
                    source_uri=row["source_uri"],
                    metadata=dict(row["metadata"]),
                )
                for row in rows
            ]
        except (OSError, KeyError, TypeError, ValueError, PlatformValidationError):
            return None

    def put(self, key: str, items: list[RetrievedItem]) -> None:
        atomic_write(
            self.path(key),
            json.dumps({"items": [asdict(item) for item in items]}, ensure_ascii=False, indent=2),
        )
