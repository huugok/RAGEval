"""Regression tests for release hardening, determinism, and security boundaries."""

from __future__ import annotations

from pathlib import Path

import pytest

from rageval.config import Settings
from rageval.domain import Chunk, Document, Evidence, SearchHit
from rageval.evaluation.judge import ClaudeCLIJudgeExecutor
from rageval.generation.base import GenerationRequest, GenerationResult
from rageval.generation.grounded import GroundedGenerator
from rageval.platform import tui
from rageval.platform.adapters.http import HTTPSystemAdapter
from rageval.platform.errors import ValidationError
from rageval.platform.model_profiles import ModelProfile, ModelRegistry
from rageval.platform.models import ModelSpec, SystemSpec
from rageval.platform.projects import ProjectRegistry
from rageval.platform.service import IvalPlatform


class _OrderedCitationProvider:
    name = "stub"

    def generate(self, request: GenerationRequest) -> GenerationResult:
        ids = [item.hit.chunk.id for item in request.evidence]
        return GenerationResult(text=f"Primera frase [{ids[1]}]. Segunda frase [{ids[0]}].")


def test_grounded_generator_citations_follow_evidence_order() -> None:
    doc = Document(
        id="doc1",
        source_uri="doc1.md",
        title="Doc 1",
        content="a b",
        content_hash="deadbeef",
    )
    items = [
        Evidence(
            hit=SearchHit(
                chunk=Chunk(
                    id=chunk_id,
                    document_id="doc1",
                    ordinal=idx,
                    text=f"Texto {chunk_id} cubre agua.",
                ),
                score=1.0 - idx * 0.1,
            ),
            rerank_score=0.9 - idx * 0.1,
            excerpt=f"Texto {chunk_id} cubre agua.",
        )
        for idx, chunk_id in enumerate(("chunk_alpha_01", "chunk_beta_02", "chunk_gamma_03"))
    ]
    gen = GroundedGenerator({"doc1": doc}, _OrderedCitationProvider(), Settings(min_confidence=0.1))
    answer = gen.generate("cubre agua", items)
    assert [c.chunk_id for c in answer.citations] == ["chunk_alpha_01", "chunk_beta_02"]


def test_tui_print_mode_and_missing_curses_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    platform = IvalPlatform(tmp_path / "ival")
    monkeypatch.setattr(tui, "curses", None)

    rc = tui.run_tui(platform, initial_view="overview", print_only=True)
    assert rc == 0
    assert "Ival" in capsys.readouterr().out

    monkeypatch.setattr(tui.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(tui.sys.stdin, "isatty", lambda: True)
    with pytest.raises(ValidationError, match="curses"):
        tui.run_tui(platform, initial_view="overview", print_only=False)


def test_model_registry_rejects_reserved_models_id(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "ival")
    with pytest.raises(ValidationError, match="reserved"):
        reg.register(
            ModelProfile(
                id="models",
                role="llm",
                spec=ModelSpec(provider="extractive", model="extractive-v1"),
            )
        )


def test_claude_cli_judge_rejects_option_like_model_or_effort() -> None:
    with pytest.raises(ValueError, match="cannot start with '-'"):
        ClaudeCLIJudgeExecutor(ModelSpec(provider="claude-cli", model="--dangerously-skip"))
    with pytest.raises(ValueError, match="cannot start with '-'"):
        ClaudeCLIJudgeExecutor(
            ModelSpec(provider="claude-cli", model="sonnet", parameters={"effort": "-x"})
        )


def test_project_init_ignores_symlinks_outside_corpus(tmp_path: Path) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP SECRET", encoding="utf-8")
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "ok.md").write_text("# Doc\n\nContenido válido.\n", encoding="utf-8")
    (corpus / "escape.md").symlink_to(outside)

    registry = ProjectRegistry(tmp_path / "ival")
    spec = registry.init("demo", corpus=corpus)
    assert spec.id == "demo"
    manifest_path = tmp_path / "ival" / "projects" / "demo" / "corpus" / "manifest.json"
    manifest_text = manifest_path.read_text(encoding="utf-8")
    assert "ok.md" in manifest_text
    assert "escape.md" not in manifest_text


def test_http_adapter_rejects_non_http_schemes_and_embedded_credentials() -> None:
    with pytest.raises(ValueError, match="http or https"):
        HTTPSystemAdapter(
            SystemSpec(
                id="bad-scheme",
                name="Bad",
                kind="http",
                config={
                    "retrieve_url": "file:///etc/passwd",
                    "generate_url": "http://localhost:8000/generate",
                },
            )
        )
    with pytest.raises(ValueError, match="must not embed credentials"):
        HTTPSystemAdapter(
            SystemSpec(
                id="bad-creds",
                name="Bad",
                kind="http",
                config={
                    "retrieve_url": "http://user:pass@localhost:8000/retrieve",
                    "generate_url": "http://localhost:8000/generate",
                },
            )
        )
