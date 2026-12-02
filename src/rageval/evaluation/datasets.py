"""Versioned golden dataset loading and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ExpectedBehavior = Literal[
    "answer", "abstain", "refuse_out_of_scope", "ask_clarification", "refuse_unsafe"
]
FactKind = Literal["amount", "date", "duration", "text"]


class Turn(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class GoldSpan(BaseModel):
    document_id: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str = ""

    @model_validator(mode="after")
    def valid_offsets(self) -> GoldSpan:
        if self.end <= self.start:
            raise ValueError("gold span end must be greater than start")
        return self


class RequiredFact(BaseModel):
    text: str
    kind: FactKind = "text"


class Review(BaseModel):
    status: Literal["pending", "accepted", "edited", "rejected"] = "pending"
    by: str = ""
    at: str = ""


class GoldenCase(BaseModel):
    id: str
    query: str
    relevant_sources: tuple[str, ...] = ()
    relevant_keywords: tuple[str, ...] = ()
    relevant_chunk_ids: tuple[str, ...] = ()
    relevant_document_ids: tuple[str, ...] = ()
    expected_facts: tuple[str, ...] = ()
    expected_answer_contains: tuple[str, ...] = ()
    intent: str = ""
    answerable: bool = True
    metadata_filters: dict[str, str] = Field(default_factory=dict)

    # v2 fields: backwards compatible with the original v1 cases.
    type: str = "factual"
    turns: tuple[Turn, ...] = ()
    gold_spans: tuple[GoldSpan, ...] = ()
    reference_answer: str = ""
    required_facts: tuple[RequiredFact, ...] = ()
    forbidden_claims: tuple[str, ...] = ()
    expected_behavior: ExpectedBehavior | None = None
    language: str = "es"
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    origin: Literal["synthetic", "real", "imported", "migrated"] = "synthetic"
    review: Review = Field(default_factory=Review)

    @field_validator("id", "query")
    @classmethod
    def non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("id and query must not be empty")
        return value

    @model_validator(mode="after")
    def normalize_v2(self) -> GoldenCase:
        if self.expected_behavior is None:
            self.expected_behavior = "answer" if self.answerable else "abstain"
        has_signal = bool(
            self.relevant_sources
            or self.relevant_keywords
            or self.relevant_chunk_ids
            or self.relevant_document_ids
            or self.gold_spans
        )
        needs_signal = self.expected_behavior == "answer" and self.origin not in {
            "imported",
            "real",
        }
        if needs_signal and not has_signal:
            raise ValueError("case needs a relevance signal")
        return self

    @property
    def is_v2(self) -> bool:
        return bool(
            self.turns
            or self.gold_spans
            or self.reference_answer
            or self.required_facts
            or self.expected_behavior != "answer"
        )


class GoldenDataset(BaseModel):
    name: str = "golden"
    version: str = "1.0"
    cases: tuple[GoldenCase, ...]

    @classmethod
    def load(cls, path: str | Path) -> GoldenDataset:
        source = Path(path)
        try:
            content = source.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"cannot read dataset {source}: {exc}") from exc
        cases: list[GoldenCase] = []
        for line_number, line in enumerate(content.splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                cases.append(GoldenCase.model_validate(json.loads(line)))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"invalid case at {source}:{line_number}: {exc}") from exc
        if not cases:
            raise ValueError(f"empty dataset: {source}")
        ids = [case.id for case in cases]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate case ids in dataset")
        return cls(cases=tuple(cases))

    def migrate_to_v2(self) -> GoldenDataset:
        """Convert v1 cases to v2 without losing them.

        Gold spans cannot be derived without the original corpus offsets, so
        they stay empty until a project validates its dataset. All v1 relevance
        signals are preserved for backwards compatibility.
        """
        migrated: list[GoldenCase] = []
        for case in self.cases:
            case_type = case.intent or ("unanswerable" if not case.answerable else "factual")
            facts = tuple(case.expected_facts) + tuple(case.expected_answer_contains)
            migrated.append(
                case.model_copy(
                    update={
                        "type": case_type,
                        "turns": (Turn(role="user", content=case.query),),
                        "reference_answer": " ".join(facts),
                        "required_facts": tuple(RequiredFact(text=fact) for fact in facts),
                        "expected_behavior": "answer" if case.answerable else "abstain",
                        "language": case.language,
                        "origin": "migrated",
                        "review": Review(status="accepted", by="migration", at="2026-12-01"),
                    }
                )
            )
        return GoldenDataset(name=self.name, version="2.0", cases=tuple(migrated))

    def save_jsonl(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        lines = [case.model_dump_json() for case in self.cases]
        destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return destination
