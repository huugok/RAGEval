"""LLM provider contract and value objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from rageval.domain import Evidence


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    """Everything a provider needs to produce a grounded answer."""

    query: str
    evidence: tuple[Evidence, ...]
    max_sentences: int = 4
    temperature: float | None = 0.0
    max_tokens: int = 0
    parameters: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GenerationResult:
    text: str
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0


@runtime_checkable
class LLMProvider(Protocol):
    name: str

    def generate(self, request: GenerationRequest) -> GenerationResult: ...
