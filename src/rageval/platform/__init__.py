"""Agent-native evaluation platform."""

from rageval.platform.adapters import make_adapter
from rageval.platform.feedback import build_feedback
from rageval.platform.models import (
    CaseResult,
    ComparisonResult,
    DatasetSpec,
    ExperimentConfig,
    ExperimentResult,
    FeedbackReport,
    Finding,
    HealthStatus,
    PlatformError,
    RecommendedAction,
    SystemSpec,
)
from rageval.platform.registry import DatasetRegistry, ExperimentStore, SystemRegistry

__all__ = [
    "CaseResult",
    "ComparisonResult",
    "DatasetRegistry",
    "DatasetSpec",
    "ExperimentConfig",
    "ExperimentResult",
    "ExperimentStore",
    "FeedbackReport",
    "Finding",
    "HealthStatus",
    "PlatformError",
    "RecommendedAction",
    "SystemRegistry",
    "SystemSpec",
    "build_feedback",
    "make_adapter",
]
