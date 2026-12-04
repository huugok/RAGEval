"""Tests for grounded generation, citations, abstention and the full pipeline."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from rageval.config import Settings
from rageval.domain import Answer, Chunk, Document, Evidence, SearchHit
from rageval.generation import (
    ContextBuilder,
    ExtractiveLLMProvider,
    GenerationRequest,
    GenerationResult,
    GroundedGenerator,
    OpenAICompatibleLLMProvider,
    RAGPipeline,
)

DOC = Document.from_source(
    "file:///policy.md", "contenido", title="Póliza", metadata={"team": "ival"}
)


def evidence(text: str, score: float = 0.9, document_id: str | None = None) -> Evidence:
    chunk = Chunk.create(document_id=document_id or DOC.id, text=text, ordinal=0)
    return Evidence(hit=SearchHit(chunk=chunk, score=score), rerank_score=score)


class FixedProvider:
    name = "fixed"

    def __init__(self, text: str) -> None:
        self.text = text

    def generate(self, request: GenerationRequest) -> GenerationResult:
        del request
        return GenerationResult(self.text)


def test_extractive_provider_copies_only_supported_sentences() -> None:
    item = evidence("La póliza cubre daños por agua. El contrato es anual.", 0.9)
    result = ExtractiveLLMProvider().generate(
        GenerationRequest(query="daños por agua", evidence=(item,), max_sentences=2)
    )
    assert f"[{item.hit.chunk.id}]" in result.text
    assert "daños por agua" in result.text
    assert "anual" not in result.text


def test_grounded_answer_has_traceable_citations() -> None:
    item = evidence("La póliza cubre daños por agua hasta 1000 EUR.", 0.9)
    generator = GroundedGenerator({DOC.id: DOC}, ExtractiveLLMProvider(), Settings())
    answer = generator.generate("¿Qué cubre la póliza?", [item], latency_ms=12.5)
    assert isinstance(answer, Answer)
    assert not answer.abstained
    assert len(answer.citations) == 1
    assert answer.citations[0].source_uri == DOC.source_uri
    assert answer.citations[0].chunk_id == item.hit.chunk.id
    assert answer.latency_ms == 12.5
    assert answer.confidence > 0


def test_uncited_claims_are_removed() -> None:
    item = evidence("Dato verificado sobre daños.", 0.9)
    provider = FixedProvider(
        f"Invención sin base. Dato verificado sobre daños [{item.hit.chunk.id}]."
    )
    generator = GroundedGenerator({DOC.id: DOC}, provider, Settings())
    answer = generator.generate("daños verificados", [item])
    assert not answer.abstained
    assert "Invención" not in answer.text
    assert len(answer.citations) == 1


def test_abstention_on_no_and_insufficient_evidence() -> None:
    generator = GroundedGenerator({DOC.id: DOC}, ExtractiveLLMProvider(), Settings())
    empty = generator.generate("¿Qué cubre la póliza?", [])
    assert empty.abstained and empty.abstention_reason == "no_results"
    assert empty.text
    unrelated = generator.generate(
        "¿Qué cubre la póliza?", [evidence("El contrato es anual.", 0.9)]
    )
    assert unrelated.abstained and unrelated.abstention_reason == "insufficient_evidence"


def test_conflicting_evidence_triggers_abstention() -> None:
    settings = Settings(conflict_margin=0.2)
    generator = GroundedGenerator({DOC.id: DOC}, ExtractiveLLMProvider(), settings)
    items = [
        evidence("La póliza cubre daños por agua", 0.9),
        evidence("No cubre daños por agua la póliza", 0.88),
    ]
    answer = generator.generate("daños por agua", items)
    assert answer.abstained and answer.abstention_reason == "conflicting_evidence"


def test_invalid_citation_markers_are_discarded() -> None:
    item = evidence("Información válida sobre daños por agua", 0.9)
    generator = GroundedGenerator(
        {DOC.id: DOC}, FixedProvider(f"Texto [{item.hit.chunk.id}] y [notreal123]."), Settings()
    )
    answer = generator.generate("daños por agua", [item])
    assert not answer.abstained
    assert len(answer.citations) == 1


def test_context_builder_respects_budget_and_includes_ids() -> None:
    items = [evidence("Texto " * 100), evidence("Segundo fragmento")]
    builder = ContextBuilder({DOC.id: DOC}, max_chars=120)
    rendered = builder.render(items)
    assert items[0].hit.chunk.id in rendered
    assert DOC.source_uri in rendered
    assert "Segundo" not in rendered
    assert "Question:" in builder.prompt("q", items)


def test_openai_compatible_llm_adapter_and_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    original_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Respuesta [abc123]"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            },
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: original_client(transport=httpx.MockTransport(handler)),
    )
    provider = OpenAICompatibleLLMProvider(
        "http://localhost:1234/v1", "model", documents={DOC.id: DOC}, input_price_per_1k=0.01
    )
    result = provider.generate(
        GenerationRequest(query="q", evidence=(evidence("texto"),), max_sentences=1)
    )
    assert result.text == "Respuesta [abc123]"
    assert result.cost_usd == pytest.approx(0.001)
    with pytest.raises(ValueError):
        OpenAICompatibleLLMProvider("", "model")


def test_openai_compatible_llm_applies_template_limits_and_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_client = httpx.Client
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Respuesta [abc123]"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: original_client(transport=httpx.MockTransport(handler)),
    )
    provider = OpenAICompatibleLLMProvider(
        "http://localhost:1234/v1",
        "model",
        prompt_template="CUSTOM {{QUESTION}}\n{{EVIDENCE}}",
    )
    provider.generate(
        GenerationRequest(
            query="the question",
            evidence=(evidence("the passage"),),
            temperature=0.2,
            max_tokens=321,
            parameters={"seed": 7, "top_p": 0.4},
        )
    )
    payload = captured
    assert payload["max_tokens"] == 321
    assert payload["temperature"] == 0.2
    assert payload["seed"] == 7
    assert payload["top_p"] == 0.4
    user_message = payload["messages"][1]["content"]  # type: ignore[index]
    assert "CUSTOM the question" in user_message
    assert "the passage" in user_message


def test_end_to_end_pipeline_ingests_and_answers(tmp_path: Path) -> None:
    documents = tmp_path / "docs"
    documents.mkdir()
    (documents / "policy.md").write_text(
        "# Póliza\n\nLa póliza cubre daños por agua hasta 1000 EUR.\n\n"
        "No cubre daños causados por negligencia.",
        encoding="utf-8",
    )
    settings = Settings(storage_backend="memory", log_json=False)
    pipeline = RAGPipeline(settings)
    report, stats = asyncio.run(pipeline.ingest(documents))
    assert report.processed == 1 and stats.total_chunks >= 1

    answer = pipeline.answer("¿Qué daños cubre la póliza?")
    assert not answer.abstained
    assert answer.citations and answer.latency_ms >= 0
    assert all(citation.source_uri.startswith("file://") for citation in answer.citations)

    missing = pipeline.answer("¿Cuál es el código postal de Marte?")
    assert missing.abstained
