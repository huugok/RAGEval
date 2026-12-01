"""Source connector contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class RawSource:
    """Content read from a source, before normalization."""

    source_id: str
    content: str
    title: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


@runtime_checkable
class SourceConnector(Protocol):
    name: str

    async def list_sources(self) -> list[str]: ...

    async def read(self, source_id: str) -> RawSource: ...
