"""Shared retrieval evidence for fair model comparisons."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rageval.platform.adapters import RetrievedItem
from rageval.platform.models import digest
from rageval.platform.registry import atomic_write, read_json


class EvidenceCache:
    """Persists retrieval results so candidate LLMs see identical evidence."""

    def __init__(self, root: Path) -> None:
        self.directory = root / "evidence"

    @staticmethod
    def key(config: Any, case_id: str) -> str:
        payload = {
            "dataset_checksum": config.dataset_checksum,
            "case_id": case_id,
            "top_k": config.top_k,
            "retrieval_mode": config.retrieval_mode,
            "reranker": config.reranker,
            "alpha": config.alpha,
            "filters": config.filters,
            # With no explicit retrieval system the first run fixes the
            # evidence for this dataset and retrieval configuration.
            "system": config.retrieval_system_id or "default",
        }
        return digest(json.dumps(payload, sort_keys=True, ensure_ascii=False))[:20]

    def path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> list[RetrievedItem] | None:
        path = self.path(key)
        if not path.is_file():
            return None
        payload = read_json(path)
        rows = payload.get("items", [])
        try:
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
        except (KeyError, TypeError, ValueError):
            return None

    def put(self, key: str, items: list[RetrievedItem]) -> None:
        atomic_write(
            self.path(key),
            json.dumps({"items": [asdict(item) for item in items]}, ensure_ascii=False, indent=2),
        )
