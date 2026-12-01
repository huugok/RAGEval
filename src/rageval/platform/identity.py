"""Helpers for reproducible experiment identity."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from rageval import __version__


def file_hash(path: str | Path) -> str:
    source = Path(path)
    if not source.is_file():
        return ""
    return hashlib.sha256(source.read_bytes()).hexdigest()


def code_revision() -> str:
    """Return the current git SHA when available, else the package version."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return __version__
    sha = result.stdout.strip()
    return sha if result.returncode == 0 and sha else __version__
