"""Versioned golden dataset loading and validation."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, field_validator, model_validator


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

    @field_validator("id", "query")
    @classmethod
    def non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("id and query must not be empty")
        return value

    @model_validator(mode="after")
    def has_signal(self) -> GoldenCase:
        if not (
            self.relevant_sources
            or self.relevant_keywords
            or self.relevant_chunk_ids
            or self.relevant_document_ids
        ):
            raise ValueError("case needs a relevance signal")
        return self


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
