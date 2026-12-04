"""Fase 2: relevance from gold text spans, independent of chunk identifiers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rageval.evaluation import GoldenCase, GoldSpan
from rageval.evaluation.metrics import recall_at_k
from rageval.evaluation.relevance import normalize_text, span_overlap, span_text
from rageval.platform.adapters import RetrievedItem
from rageval.platform.errors import NotFoundError
from rageval.platform.models import ExperimentConfig
from rageval.platform.registry import DatasetRegistry
from rageval.platform.runner import resolve_relevant

TEXT = "La póliza cubre hasta 1.000 € por daños por agua. El incendio llega a 5000 EUR."
GOLD = "hasta 1.000 € por daños por agua"


def case_with_span(**kwargs: object) -> GoldenCase:
    payload: dict[str, object] = {
        "id": "c-gold",
        "query": "¿Cuánto cubre por agua?",
        "relevant_sources": ["policy.md"],
        "gold_spans": (GoldSpan(document_id="policy", start=0, end=len(GOLD), text=GOLD),),
    }
    payload.update(kwargs)
    return GoldenCase.model_validate(payload)


def chunked(text: str, size: int, document_id: str = "policy.md") -> list[RetrievedItem]:
    return [
        RetrievedItem(
            chunk_id=f"system-{size}-{start}",
            text=text[start : start + size],
            document_id=document_id,
            source_uri=f"corpus/{document_id}",
        )
        for start in range(0, len(text), size)
    ]


def test_normalization_makes_formatting_irrelevant() -> None:
    assert normalize_text("1.000 €") == normalize_text("1000 EUR")
    assert normalize_text("Daños por agua") == normalize_text("danos POR agua")
    assert span_overlap(GOLD, "Hasta 1000 eur por daños por agua") == 1.0
    assert span_overlap(GOLD, "agua") == 0.0
    assert span_overlap(GOLD, "por agua") == 0.0
    assert span_overlap(GOLD, "Sin relación con el texto") < 0.2


def test_two_chunkings_get_the_same_recall_with_different_chunk_ids() -> None:
    case = case_with_span()
    recalls: list[float] = []
    for items in (chunked(TEXT, 20), chunked(TEXT, 30)):
        relevant, ids, method = resolve_relevant(case, items, 10)
        assert method == "gold_spans"
        assert ids and set(ids) == relevant
        retrieved = [item.chunk_id for item in items]
        recalls.append(recall_at_k(retrieved, relevant, 10))
    assert recalls == [1.0, 1.0]
    assert {item.chunk_id for item in chunked(TEXT, 20)} != {
        item.chunk_id for item in chunked(TEXT, 30)
    }


def test_overlap_threshold_is_configurable_and_in_the_experiment_id() -> None:
    case = case_with_span()
    items = [
        RetrievedItem(
            chunk_id="partial",
            text="por daños por agua y más texto",
            document_id="policy.md",
        )
    ]
    assert resolve_relevant(case, items, 10, gold_span_overlap=0.9)[1] == []
    assert resolve_relevant(case, items, 10, gold_span_overlap=0.3)[1] == ["partial"]
    one_word = [RetrievedItem(chunk_id="tiny", text="agua", document_id="policy.md")]
    assert resolve_relevant(case, one_word, 10)[1] == []
    base = ExperimentConfig(system_id="s", dataset_id="d")
    strict = ExperimentConfig(system_id="s", dataset_id="d", gold_span_overlap=0.9)
    assert base.experiment_id != strict.experiment_id


def test_span_offsets_are_read_from_the_registered_corpus(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "policy.txt").write_text(TEXT, encoding="utf-8")
    start = TEXT.index(GOLD)
    case = case_with_span(
        gold_spans=(GoldSpan(document_id="policy", start=start, end=start + len(GOLD)),)
    )
    items = chunked(TEXT, 30)
    _, _, method = resolve_relevant(case, items, 10)
    assert method == "legacy_fallback"
    relevant, ids, method = resolve_relevant(case, items, 10, corpus_source=str(corpus))
    assert method == "gold_spans"
    assert ids and set(ids) == relevant
    assert span_text(case.gold_spans[0], corpus) == GOLD


def test_v1_signals_still_work_and_fallback_is_reported() -> None:
    legacy = GoldenCase(
        id="v1",
        query="q",
        relevant_chunk_ids=("fixed-id",),
        relevant_keywords=("daños",),
    )
    items = [RetrievedItem(chunk_id="fixed-id", text="otro texto", document_id="x")]
    assert resolve_relevant(legacy, items, 10)[2] == "legacy_v1"
    unresolved = case_with_span(gold_spans=(GoldSpan(document_id="policy", start=0, end=10),))
    assert resolve_relevant(unresolved, items, 10)[2] == "legacy_fallback"


def test_document_mismatch_does_not_create_a_false_positive() -> None:
    case = case_with_span()
    items = [
        RetrievedItem(
            chunk_id="other",
            text=GOLD,
            document_id="another-document.md",
            source_uri="corpus/another-document.md",
        )
    ]
    assert resolve_relevant(case, items, 10)[1] == []


def test_registry_and_cli_keep_the_corpus_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from rageval.ival_cli import main

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "policy.txt").write_text(TEXT, encoding="utf-8")
    dataset = tmp_path / "cases.jsonl"
    payload = json.dumps(case_with_span().model_dump(mode="json")) + "\n"
    dataset.write_text(payload, encoding="utf-8")

    registry = DatasetRegistry(tmp_path)
    spec = registry.register(dataset, dataset_id="gold-v2", corpus=corpus)
    assert spec.corpus_source == str(corpus)
    with pytest.raises(NotFoundError):
        registry.register(dataset, dataset_id="bad", corpus=tmp_path / "missing")

    monkeypatch.setenv("RAGEVAL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RAG_LOG_LEVEL", "ERROR")
    assert (
        main(
            [
                "datasets",
                "register",
                str(dataset),
                "--id",
                "cli-gold",
                "--corpus",
                str(corpus),
            ]
        )
        == 0
    )
    capsys.readouterr()
    registered = DatasetRegistry(tmp_path / "home").get("cli-gold")
    assert registered.corpus_source == str(corpus)
