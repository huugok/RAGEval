"""Ingestion package."""

from rageval.ingestion.base import RawSource, SourceConnector
from rageval.ingestion.filesystem import LocalDirectoryConnector
from rageval.ingestion.pipeline import IngestionOutcome, IngestionPipeline, IngestionReport

__all__ = [
    "IngestionOutcome",
    "IngestionPipeline",
    "IngestionReport",
    "LocalDirectoryConnector",
    "RawSource",
    "SourceConnector",
]
