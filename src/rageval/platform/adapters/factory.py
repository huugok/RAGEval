"""Adapter factory: only known kinds, never dynamic imports."""

from __future__ import annotations

from rageval.platform.adapters.base import RAGSystemAdapter
from rageval.platform.adapters.http import HTTPSystemAdapter
from rageval.platform.adapters.local import LocalSystemAdapter
from rageval.platform.models import SystemSpec


def make_adapter(spec: SystemSpec) -> RAGSystemAdapter:
    if spec.kind == "local":
        return LocalSystemAdapter(spec)
    if spec.kind == "http":
        return HTTPSystemAdapter(spec)
    raise ValueError(f"unsupported adapter kind: {spec.kind}")
