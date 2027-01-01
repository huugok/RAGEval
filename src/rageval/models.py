"""Typed Pydantic contracts for golden datasets, runs, reports, comparisons, and answer reviews."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from rageval.errors import NotFoundError, ValidationError

CaseType = Literal[
    "factual",
    "numeric",
    "multi_hop",
    "comparison",
    "procedure",
    "unanswerable",
]
Difficulty = Literal["easy", "medium", "hard"]
Severity = Literal["critical", "high", "medium", "low", "info"]
AnswerVerdict = Literal["pass", "partial", "fail"]
CompareVerdict = Literal["improved", "regressed", "tie"]


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class GoldSpan(BaseModel):
    """A key excerpt of documentation required to answer a question correctly."""

    document_id: str
    text: str = ""
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, gt=0)

    @field_validator("document_id")
    @classmethod
    def non_empty_document_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("document_id must not be empty")
        return cleaned

    @model_validator(mode="after")
    def validate_span_source(self) -> GoldSpan:
        has_text = bool(self.text.strip())
        has_start = self.start is not None
        has_end = self.end is not None
        if has_start != has_end:
            raise ValueError("start and end offsets must be provided together")
        if self.start is not None and self.end is not None and self.end <= self.start:
            raise ValueError("gold span end must be greater than start")
        if not has_text and self.start is None:
            raise ValueError("gold span requires either non-empty text or start/end offsets")
        return self


class GoldenCase(BaseModel):
    """One question and the golden documentation excerpts needed to answer it."""

    id: str
    query: str
    gold_spans: tuple[GoldSpan, ...] = ()
    answerable: bool = True
    type: str = "factual"
    difficulty: Difficulty = "medium"
    language: str = "es"
    key_points: tuple[str, ...] = ()
    notes: str = ""

    @field_validator("id", "query")
    @classmethod
    def non_empty_strings(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("id and query must not be empty")
        return cleaned

    @model_validator(mode="after")
    def check_answerable_spans(self) -> GoldenCase:
        if self.answerable and not self.gold_spans:
            raise ValueError("answerable case must define at least one gold_span")
        if not self.answerable and self.gold_spans:
            raise ValueError("unanswerable case must not define gold_spans")
        return self


class GoldenDataset(BaseModel):
    """Collection of golden evaluation cases loaded from or saved to JSONL."""

    cases: tuple[GoldenCase, ...]

    @classmethod
    def load(cls, path: str | Path) -> GoldenDataset:
        source = Path(path)
        if not source.is_file():
            raise NotFoundError(
                f"dataset file not found: {source}",
                "verify the path to the golden dataset JSONL file",
            )
        try:
            content = source.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValidationError(f"cannot read dataset {source}: {exc}") from exc

        cases: list[GoldenCase] = []
        for line_no, raw in enumerate(content.splitlines(), start=1):
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            try:
                cases.append(GoldenCase.model_validate(json.loads(stripped)))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValidationError(
                    f"invalid golden case at {source}:{line_no}: {exc}",
                    "fix the JSONL line to match the GoldenCase schema",
                ) from exc

        if not cases:
            raise ValidationError(
                f"dataset is empty: {source}",
                "add at least one GoldenCase line to the JSONL file",
            )

        ids = [case.id for case in cases]
        if len(ids) != len(set(ids)):
            seen: set[str] = set()
            dups = sorted({cid for cid in ids if cid in seen or seen.add(cid)})  # type: ignore[func-returns-value]
            raise ValidationError(
                f"duplicate case ids in dataset: {', '.join(dups)}",
                "ensure every GoldenCase has a unique id",
            )
        return cls(cases=tuple(cases))

    def save_jsonl(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        lines = [case.model_dump_json(exclude_none=True) for case in self.cases]
        destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return destination

    @property
    def content_sha256(self) -> str:
        canonical = "\n".join(case.model_dump_json(exclude_none=True) for case in self.cases)
        return sha256_text(canonical)


class RetrievedItem(BaseModel):
    """A single chunk returned by a RAG retrieval or reranking stage."""

    text: str
    chunk_id: str = ""
    document_id: str = ""
    source_uri: str = ""
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("text")
    @classmethod
    def non_empty_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("retrieved item text must not be empty")
        return value


class RunEntry(BaseModel):
    """RAG execution output for a single golden case (stack-agnostic JSONL contract)."""

    case_id: str
    retrieved: tuple[RetrievedItem, ...] = ()
    reranked: tuple[RetrievedItem, ...] | None = None
    answer: str | None = None
    retrieval_ms: float | None = Field(default=None, ge=0.0)
    rerank_ms: float | None = Field(default=None, ge=0.0)
    generation_ms: float | None = Field(default=None, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("case_id")
    @classmethod
    def non_empty_case_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("case_id must not be empty")
        return cleaned


def load_run_entries(path: str | Path) -> list[RunEntry]:
    source = Path(path)
    if not source.is_file():
        raise NotFoundError(
            f"run file not found: {source}",
            "generate a results JSONL file from your RAG pipeline first",
        )
    try:
        content = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValidationError(f"cannot read run file {source}: {exc}") from exc

    entries: list[RunEntry] = []
    for line_no, raw in enumerate(content.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            entries.append(RunEntry.model_validate(json.loads(stripped)))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValidationError(
                f"invalid run entry at {source}:{line_no}: {exc}",
                "fix the JSONL line to match the RunEntry schema",
            ) from exc

    if not entries:
        raise ValidationError(f"run file is empty: {source}")

    ids = [entry.case_id for entry in entries]
    if len(ids) != len(set(ids)):
        seen: set[str] = set()
        dups = sorted({cid for cid in ids if cid in seen or seen.add(cid)})  # type: ignore[func-returns-value]
        raise ValidationError(
            f"duplicate case_id entries in run file: {', '.join(dups)}",
            "emit exactly one RunEntry per golden case_id",
        )
    return entries


class StageMetrics(BaseModel):
    """Aggregated retrieval or reranking metrics across answerable cases."""

    case_count: int
    mrr: float
    recall_at_k: dict[str, float]
    hit_rate_at_k: dict[str, float]
    full_coverage_at_k: dict[str, float]
    ndcg_at_k: dict[str, float]
    precision_at_k: dict[str, float]
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None


class RerankImpact(BaseModel):
    """Pre-rerank vs post-rerank metric deltas and case-level rank transitions."""

    primary_k: int
    delta_mrr: float
    delta_recall_at_k: dict[str, float]
    delta_hit_rate_at_k: dict[str, float]
    delta_full_coverage_at_k: dict[str, float]
    delta_ndcg_at_k: dict[str, float]
    delta_precision_at_k: dict[str, float]
    improved_cases: int
    degraded_cases: int
    unchanged_cases: int
    promoted_to_top1: int
    lost_in_rerank_case_ids: list[str] = Field(default_factory=list)
    degraded_case_ids: list[str] = Field(default_factory=list)


class CaseStageResult(BaseModel):
    """Per-case evaluation metrics for one stage (retrieval or reranking)."""

    item_count: int
    matched_span_count: int
    total_span_count: int
    first_hit_rank: int | None
    mrr: float
    recall_at_k: dict[str, float]
    hit_rate_at_k: dict[str, float]
    full_coverage_at_k: dict[str, float]
    ndcg_at_k: dict[str, float]
    precision_at_k: dict[str, float]
    matched_chunk_indices: list[int] = Field(default_factory=list)


class AnswerReview(BaseModel):
    """Answer writing evaluation produced by the developer's own coding model."""

    case_id: str
    correctness: int = Field(ge=0, le=2)
    faithfulness: int = Field(ge=0, le=2)
    completeness: int = Field(ge=0, le=2)
    verdict: AnswerVerdict
    rationale: str = ""

    @field_validator("case_id")
    @classmethod
    def non_empty_case_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("case_id must not be empty")
        return cleaned


class CaseEvaluation(BaseModel):
    """Full evaluation breakdown for a single golden case."""

    case_id: str
    query: str
    type: str
    difficulty: Difficulty
    answerable: bool
    missing_from_run: bool = False
    retrieval: CaseStageResult | None = None
    reranking: CaseStageResult | None = None
    delta_mrr: float | None = None
    delta_ndcg_at_primary_k: float | None = None
    lost_in_rerank: bool = False
    has_answer: bool = False
    answer_review: AnswerReview | None = None


class DiagnosticFinding(BaseModel):
    """Deterministic, evidence-backed diagnostic finding for the developer's agent."""

    code: str
    severity: Severity
    title: str
    detail: str
    metric_values: dict[str, float] = Field(default_factory=dict)
    case_ids: list[str] = Field(default_factory=list)
    suggestion: str = ""


class AnswerSummary(BaseModel):
    """Aggregated summary of imported model-evaluated answers plus root-cause attribution."""

    reviewed_cases: int
    pass_rate: float
    partial_rate: float
    fail_rate: float
    mean_correctness: float
    mean_faithfulness: float
    mean_completeness: float
    retrieval_ok_and_answer_pass: int
    retrieval_ok_but_answer_fail: int
    retrieval_miss_and_answer_fail: int
    retrieval_miss_but_answer_pass: int
    generation_failure_case_ids: list[str] = Field(default_factory=list)
    retrieval_failure_case_ids: list[str] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    """Complete deterministic evaluation report for one RAG run."""

    schema_version: str = "2.0"
    dataset_sha256: str
    run_sha256: str
    ks: list[int]
    primary_k: int
    overlap_threshold: float
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    evaluated_cases: int
    missing_cases: int
    retrieval: StageMetrics
    reranking: StageMetrics | None = None
    rerank_impact: RerankImpact | None = None
    by_type: dict[str, dict[str, float]] = Field(default_factory=dict)
    by_difficulty: dict[str, dict[str, float]] = Field(default_factory=dict)
    diagnostics: list[DiagnosticFinding] = Field(default_factory=list)
    answer_summary: AnswerSummary | None = None
    cases: list[CaseEvaluation] = Field(default_factory=list)


class ReviewContextChunk(BaseModel):
    """Context chunk shown to the developer's model during answer evaluation."""

    rank: int
    document_id: str = ""
    chunk_id: str = ""
    score: float | None = None
    matches_gold: bool
    matched_span_indices: list[int] = Field(default_factory=list)
    text: str


class AnswerReviewItem(BaseModel):
    """Compact review item for the developer's coding model to score one RAG answer."""

    case_id: str
    query: str
    type: str
    difficulty: Difficulty
    answerable: bool
    gold_excerpts: list[dict[str, str]]
    key_points: list[str]
    notes: str = ""
    context_stage: Literal["reranked", "retrieved", "none"]
    context_used: list[ReviewContextChunk]
    gold_spans_covered: int
    total_gold_spans: int
    answer: str


class AnswerReviewBundle(BaseModel):
    """Structured review packet handed to the developer's coding model."""

    schema_version: str = "2.0"
    dataset_sha256: str
    run_sha256: str
    total_items: int
    rubric: dict[str, str]
    output_schema: dict[str, Any]
    items: list[AnswerReviewItem]


class MetricDiff(BaseModel):
    """Paired bootstrap comparison for one metric between baseline and candidate."""

    metric: str
    baseline: float
    candidate: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    significant: bool
    verdict: CompareVerdict
    wins: int
    losses: int
    ties: int
    n: int
    underpowered: bool
    warning: str = ""


class ComparisonReport(BaseModel):
    """Statistical A/B comparison between two EvaluationReports."""

    schema_version: str = "2.0"
    dataset_sha256: str
    baseline_run_sha256: str
    candidate_run_sha256: str
    primary_k: int
    min_effect: float
    seed: int
    paired_cases: int
    overall_verdict: CompareVerdict
    summary: str
    retrieval: list[MetricDiff] = Field(default_factory=list)
    reranking: list[MetricDiff] = Field(default_factory=list)
    answers: list[MetricDiff] = Field(default_factory=list)
    top_improved_case_ids: list[str] = Field(default_factory=list)
    top_regressed_case_ids: list[str] = Field(default_factory=list)
