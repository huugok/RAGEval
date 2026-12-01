"""Local filesystem source connector."""

from __future__ import annotations

import asyncio
from pathlib import Path

from rageval.ingestion.base import RawSource

DEFAULT_EXTENSIONS = frozenset({".md", ".markdown", ".mdx", ".txt", ".rst"})


class LocalDirectoryConnector:
    """Recursively reads text documents from a directory.

    Hidden files/directories are ignored, symlinks that escape the root are
    rejected, and reads run in a worker thread to keep callers async.
    """

    name = "local-directory"

    def __init__(self, root: str | Path, extensions: frozenset[str] = DEFAULT_EXTENSIONS) -> None:
        self.root = Path(root).expanduser().resolve()
        self.extensions = extensions
        if not self.root.is_dir():
            raise ValueError(f"not a directory: {self.root}")

    def _path_for(self, source_id: str) -> Path:
        path = (self.root / source_id).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"source escapes root directory: {source_id}")
        return path

    async def list_sources(self) -> list[str]:
        def scan() -> list[str]:
            found: list[str] = []
            for path in self.root.rglob("*"):
                if any(part.startswith(".") for part in path.relative_to(self.root).parts):
                    continue
                if not path.is_file() or path.suffix.casefold() not in self.extensions:
                    continue
                resolved = path.resolve()
                if not resolved.is_relative_to(self.root):
                    continue
                found.append(path.relative_to(self.root).as_posix())
            return sorted(found)

        return await asyncio.to_thread(scan)

    async def read(self, source_id: str) -> RawSource:
        path = self._path_for(source_id)

        def load() -> RawSource:
            content = path.read_text(encoding="utf-8")
            return RawSource(
                source_id=f"file://{path.as_posix()}",
                content=content,
                title=path.stem,
                metadata={"extension": path.suffix.lstrip(".").casefold(), "connector": self.name},
            )

        return await asyncio.to_thread(load)
