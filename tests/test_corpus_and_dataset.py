"""Tests for corpus inspection, symlink safety, dataset validation, coverage, and freezing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rageval.corpus import inspect_corpus, load_corpus_documents
from rageval.dataset import coverage_report, freeze_dataset, validate_dataset
from rageval.errors import NotFoundError, ValidationError
from rageval.models import GoldenCase, GoldenDataset, GoldSpan

CORPUS = Path(__file__).resolve().parents[1] / "datasets" / "golden" / "documents"
GOLDEN = Path(__file__).resolve().parents[1] / "datasets" / "golden" / "golden.jsonl"


def test_inspect_corpus_lists_documents_and_offsets() -> None:
    info = inspect_corpus(CORPUS, max_passages=20)
    assert info["document_count"] == 6
    assert info["total_passages"] >= 12
    for passage in info["passages"]:
        assert passage["end"] > passage["start"]
        assert passage["text"]

    single = inspect_corpus(CORPUS, doc_id="policy")
    assert single["document_count"] == 1
    assert single["documents"][0]["document_id"] == "policy"


def test_corpus_blocks_symlink_escape(tmp_path: Path) -> None:
    secret = tmp_path / "secret.md"
    secret.write_text("# Secret\n\nDo not leak this file.\n", encoding="utf-8")
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "valid.md").write_text("# Valid\n\nAllowed corpus content.\n", encoding="utf-8")
    (corpus_dir / "escape.md").symlink_to(secret)

    docs = load_corpus_documents(corpus_dir)
    assert [doc.document_id for doc in docs] == ["valid"]


def test_validate_sample_golden_dataset_and_resolve_offsets() -> None:
    dataset = GoldenDataset.load(GOLDEN)
    report, resolved = validate_dataset(dataset, CORPUS, resolve_offsets=True)
    assert report["valid"] is True
    assert report["error_count"] == 0
    assert report["coverage"]["document_coverage_ratio"] == 1.0
    assert report["coverage"]["uncovered_document_ids"] == []
    # Every answerable span now has exact character offsets.
    for case in resolved.cases:
        for span in case.gold_spans:
            assert span.start is not None
            assert span.end is not None
            assert span.end > span.start


def test_validate_catches_missing_doc_bad_excerpt_and_warnings() -> None:
    ds = GoldenDataset(
        cases=(
            GoldenCase(
                id="q1",
                query="La póliza cubre daños por agua hasta 1000 EUR.",
                gold_spans=(
                    GoldSpan(
                        document_id="policy",
                        text="La póliza cubre daños por agua hasta 1000 EUR.",
                    ),
                ),
            ),
            GoldenCase(
                id="q2",
                query="¿Cuál es la política de vacaciones?",
                gold_spans=(GoldSpan(document_id="missing_doc", text="algún texto"),),
            ),
            GoldenCase(
                id="q3",
                query="¿Qué dice la póliza sobre terremotos?",
                gold_spans=(GoldSpan(document_id="policy", text="Cubre terremotos al 100%"),),
            ),
        )
    )
    report, _ = validate_dataset(ds, CORPUS, resolve_offsets=True)
    assert report["valid"] is False
    error_codes = {err["code"] for err in report["errors"]}
    warning_codes = {warn["code"] for warn in report["warnings"]}
    assert {"missing_document", "excerpt_not_found"} <= error_codes
    assert {"query_copies_passage", "uncovered_documents"} <= warning_codes


def test_freeze_dataset_single_and_split_and_immutability(tmp_path: Path) -> None:
    ds = GoldenDataset.load(GOLDEN)

    single_dir = tmp_path / "v1_single"
    manifest = freeze_dataset(ds, CORPUS, single_dir)
    assert manifest["frozen"] is True
    assert "golden" in manifest["files"]
    assert (single_dir / "golden.jsonl").is_file()
    assert json.loads((single_dir / "manifest.json").read_text())["frozen"] is True

    # Freezing into the same directory again must fail.
    with pytest.raises(ValidationError, match="already contains a frozen dataset"):
        freeze_dataset(ds, CORPUS, single_dir)

    split_dir = tmp_path / "v1_split"
    split_manifest = freeze_dataset(ds, CORPUS, split_dir, split="60/40", seed=7)
    assert set(split_manifest["files"]) == {"dev", "test"}
    dev_ds = GoldenDataset.load(split_dir / "dev.jsonl")
    test_ds = GoldenDataset.load(split_dir / "test.jsonl")
    assert len(dev_ds.cases) + len(test_ds.cases) == len(ds.cases)
    assert {c.id for c in dev_ds.cases}.isdisjoint({c.id for c in test_ds.cases})


def test_coverage_and_missing_corpus_errors() -> None:
    ds = GoldenDataset.load(GOLDEN)
    cov = coverage_report(ds, CORPUS)
    assert cov["total_cases"] == 10
    assert cov["answerable_cases"] == 8
    assert cov["unanswerable_cases"] == 2
    assert cov["multi_span_cases"] == 5

    with pytest.raises(NotFoundError):
        inspect_corpus("/nonexistent/corpus/path")
