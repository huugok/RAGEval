"""RAGEval — lightweight, zero-API-key, agent-native RAG evaluation toolkit."""

from rageval.answers import (
    import_answer_reviews,
    load_answer_reviews,
    prepare_answer_review,
    render_answer_bundle_markdown,
)
from rageval.compare import compare_reports
from rageval.corpus import CorpusDocument, CorpusPassage, inspect_corpus, load_corpus_documents
from rageval.dataset import coverage_report, freeze_dataset, validate_dataset
from rageval.errors import NotFoundError, RAGEvalError, RuntimeToolError, ValidationError
from rageval.evaluator import evaluate_run, render_report_markdown
from rageval.models import (
    AnswerReview,
    AnswerReviewBundle,
    AnswerReviewItem,
    AnswerSummary,
    CaseEvaluation,
    ComparisonReport,
    DiagnosticFinding,
    EvaluationReport,
    GoldenCase,
    GoldenDataset,
    GoldSpan,
    MetricDiff,
    RerankImpact,
    RetrievedItem,
    RunEntry,
    StageMetrics,
    load_run_entries,
)

__version__ = "0.2.0"

__all__ = [
    "AnswerReview",
    "AnswerReviewBundle",
    "AnswerReviewItem",
    "AnswerSummary",
    "CaseEvaluation",
    "ComparisonReport",
    "CorpusDocument",
    "CorpusPassage",
    "DiagnosticFinding",
    "EvaluationReport",
    "GoldSpan",
    "GoldenCase",
    "GoldenDataset",
    "MetricDiff",
    "NotFoundError",
    "RAGEvalError",
    "RerankImpact",
    "RetrievedItem",
    "RunEntry",
    "RuntimeToolError",
    "StageMetrics",
    "ValidationError",
    "__version__",
    "compare_reports",
    "coverage_report",
    "evaluate_run",
    "freeze_dataset",
    "import_answer_reviews",
    "inspect_corpus",
    "load_answer_reviews",
    "load_corpus_documents",
    "load_run_entries",
    "prepare_answer_review",
    "render_answer_bundle_markdown",
    "render_report_markdown",
    "validate_dataset",
]
