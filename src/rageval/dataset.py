"""Golden dataset validation, offset resolution, coverage analysis, and freezing."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from rageval.corpus import CorpusDocument, load_corpus_documents
from rageval.errors import ValidationError
from rageval.models import GoldenCase, GoldenDataset, GoldSpan, sha256_file
from rageval.relevance import find_document, locate_span, span_overlap
from rageval.text import normalize_text


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def _coverage_stats(
    cases: tuple[GoldenCase, ...],
    documents: list[CorpusDocument],
) -> dict[str, Any]:
    all_docs = [doc.document_id for doc in documents]
    doc_hits: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    difficulty_counts: Counter[str] = Counter()
    multi_span_count = 0
    unanswerable_count = 0

    for case in cases:
        type_counts[case.type] += 1
        difficulty_counts[case.difficulty] += 1
        if not case.answerable:
            unanswerable_count += 1
        if len(case.gold_spans) > 1:
            multi_span_count += 1
        seen_docs: set[str] = set()
        for span in case.gold_spans:
            doc = find_document(span.document_id, documents)
            key = doc.document_id if doc is not None else span.document_id
            seen_docs.add(key)
        for key in seen_docs:
            doc_hits[key] += 1

    covered_docs = sorted(doc_id for doc_id in all_docs if doc_hits.get(doc_id, 0) > 0)
    uncovered_docs = sorted(doc_id for doc_id in all_docs if doc_hits.get(doc_id, 0) == 0)
    coverage_ratio = round(len(covered_docs) / len(all_docs), 4) if all_docs else 0.0

    return {
        "total_cases": len(cases),
        "answerable_cases": len(cases) - unanswerable_count,
        "unanswerable_cases": unanswerable_count,
        "multi_span_cases": multi_span_count,
        "total_documents": len(all_docs),
        "covered_documents": len(covered_docs),
        "document_coverage_ratio": coverage_ratio,
        "uncovered_document_ids": uncovered_docs,
        "cases_per_document": dict(sorted(doc_hits.items())),
        "by_type": dict(sorted(type_counts.items())),
        "by_difficulty": dict(sorted(difficulty_counts.items())),
    }


def coverage_report(
    dataset: GoldenDataset,
    corpus_dir: str | Path,
) -> dict[str, Any]:
    """Compute corpus and taxonomy coverage for a golden dataset."""
    documents = load_corpus_documents(corpus_dir)
    return _coverage_stats(dataset.cases, documents)


def validate_dataset(
    dataset: GoldenDataset,
    corpus_dir: str | Path,
    *,
    resolve_offsets: bool = False,
    copy_threshold: float = 0.85,
    duplicate_threshold: float = 0.9,
) -> tuple[dict[str, Any], GoldenDataset]:
    """Validate golden cases against the corpus and optionally resolve exact span offsets."""
    documents = load_corpus_documents(corpus_dir)
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    resolved_cases: list[GoldenCase] = []
    normalized_queries: list[tuple[str, str]] = []

    for case in dataset.cases:
        norm_q = normalize_text(case.query)
        for prev_id, prev_q in normalized_queries:
            if prev_q and norm_q:
                ratio = SequenceMatcher(None, prev_q, norm_q, autojunk=False).ratio()
                if ratio >= duplicate_threshold:
                    warnings.append(
                        {
                            "case_id": case.id,
                            "code": "near_duplicate_query",
                            "detail": (f"query is {ratio:.0%} similar to case '{prev_id}'"),
                        }
                    )
                    break
        normalized_queries.append((case.id, norm_q))

        new_spans: list[GoldSpan] = []
        for span_idx, span in enumerate(case.gold_spans):
            doc = find_document(span.document_id, documents)
            if doc is None:
                errors.append(
                    {
                        "case_id": case.id,
                        "span_index": span_idx,
                        "code": "missing_document",
                        "detail": f"document '{span.document_id}' does not exist in corpus",
                    }
                )
                new_spans.append(span)
                continue

            resolved_text = span.text.strip()
            resolved_start = span.start
            resolved_end = span.end

            if resolved_start is not None and resolved_end is not None:
                if resolved_end > len(doc.content):
                    errors.append(
                        {
                            "case_id": case.id,
                            "span_index": span_idx,
                            "code": "invalid_offsets",
                            "detail": (
                                f"offsets [{resolved_start}, {resolved_end}] exceed "
                                f"document '{doc.document_id}' length ({len(doc.content)})"
                            ),
                        }
                    )
                    new_spans.append(span)
                    continue
                sliced = doc.content[resolved_start:resolved_end].strip()
                if not sliced:
                    errors.append(
                        {
                            "case_id": case.id,
                            "span_index": span_idx,
                            "code": "empty_span_slice",
                            "detail": (
                                f"offsets [{resolved_start}, {resolved_end}] in "
                                f"'{doc.document_id}' slice empty text"
                            ),
                        }
                    )
                    new_spans.append(span)
                    continue
                if resolved_text and span_overlap(resolved_text, sliced) < 0.85:
                    errors.append(
                        {
                            "case_id": case.id,
                            "span_index": span_idx,
                            "code": "span_text_offset_mismatch",
                            "detail": (
                                f"provided text does not match offsets "
                                f"[{resolved_start}, {resolved_end}] in '{doc.document_id}'"
                            ),
                        }
                    )
                    new_spans.append(span)
                    continue
                if not resolved_text:
                    resolved_text = sliced
            else:
                located = locate_span(doc.content, resolved_text)
                if located is None:
                    errors.append(
                        {
                            "case_id": case.id,
                            "span_index": span_idx,
                            "code": "excerpt_not_found",
                            "detail": (
                                f"gold span text was not found in document '{doc.document_id}'"
                            ),
                        }
                    )
                    new_spans.append(span)
                    continue
                resolved_start, resolved_end = located
                if resolve_offsets:
                    resolved_text = doc.content[resolved_start:resolved_end].strip()

            # Check anti-copying: avoid trivial questions that copy the passage verbatim.
            if resolved_text and len(norm_q.split()) >= 5:
                overlap = span_overlap(case.query, resolved_text)
                if overlap >= copy_threshold:
                    warnings.append(
                        {
                            "case_id": case.id,
                            "span_index": span_idx,
                            "code": "query_copies_passage",
                            "detail": (
                                f"query overlaps {overlap:.0%} with gold span text; "
                                "rephrase so retrieval is not trivially lexical"
                            ),
                        }
                    )

            if resolve_offsets:
                new_spans.append(
                    GoldSpan(
                        document_id=doc.document_id,
                        text=resolved_text,
                        start=resolved_start,
                        end=resolved_end,
                    )
                )
            else:
                new_spans.append(span)

        resolved_cases.append(case.model_copy(update={"gold_spans": tuple(new_spans)}))

    resolved_dataset = GoldenDataset(cases=tuple(resolved_cases))
    coverage = _coverage_stats(resolved_dataset.cases, documents)
    if coverage["uncovered_document_ids"]:
        warnings.append(
            {
                "code": "uncovered_documents",
                "detail": (
                    f"{len(coverage['uncovered_document_ids'])} document(s) have no golden cases"
                ),
                "document_ids": coverage["uncovered_document_ids"],
            }
        )

    summary = {
        "valid": len(errors) == 0,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "coverage": coverage,
        "dataset_sha256": resolved_dataset.content_sha256,
    }
    return summary, resolved_dataset


def _parse_split(split: str) -> tuple[float, float]:
    parts = split.strip().split("/")
    if len(parts) != 2:
        raise ValidationError(
            f"invalid split '{split}'",
            "use the format '<dev>/<test>', e.g. '60/40' or '70/30'",
        )
    try:
        dev_ratio = float(parts[0])
        test_ratio = float(parts[1])
    except ValueError as exc:
        raise ValidationError(f"invalid split '{split}': numbers required") from exc
    if dev_ratio <= 0 or test_ratio <= 0:
        raise ValidationError("split ratios must both be positive")
    total = dev_ratio + test_ratio
    return dev_ratio / total, test_ratio / total


def freeze_dataset(
    dataset: GoldenDataset,
    corpus_dir: str | Path,
    output_dir: str | Path,
    *,
    split: str = "",
    seed: int = 7,
) -> dict[str, Any]:
    """Validate, resolve offsets, and write an immutable frozen golden dataset + manifest."""
    out = Path(output_dir)
    manifest_path = out / "manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("frozen"):
            raise ValidationError(
                f"target directory '{out}' already contains a frozen dataset",
                "choose a new version directory (e.g. datasets/v2) instead of overwriting",
            )

    report, resolved = validate_dataset(dataset, corpus_dir, resolve_offsets=True)
    if not report["valid"]:
        raise ValidationError(
            f"cannot freeze invalid dataset ({report['error_count']} error(s))",
            "run 'rageval dataset validate' and fix all errors before freezing",
        )

    out.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, dict[str, Any]] = {}

    if split:
        dev_frac, _ = _parse_split(split)
        if len(resolved.cases) < 2:
            raise ValidationError("at least 2 cases are required to create a dev/test split")
        rng = random.Random(seed)
        buckets: dict[str, list[GoldenCase]] = defaultdict(list)
        for case in resolved.cases:
            buckets[case.type].append(case)
        dev_cases: list[GoldenCase] = []
        test_cases: list[GoldenCase] = []
        for bucket_key in sorted(buckets):
            bucket = list(buckets[bucket_key])
            rng.shuffle(bucket)
            cut = max(1, round(len(bucket) * dev_frac)) if len(bucket) > 1 else 1
            if cut >= len(bucket) and len(bucket) > 1:
                cut = len(bucket) - 1
            dev_cases.extend(bucket[:cut])
            test_cases.extend(bucket[cut:])
        if not test_cases:
            test_cases.append(dev_cases.pop())

        dev_ds = GoldenDataset(cases=tuple(sorted(dev_cases, key=lambda c: c.id)))
        test_ds = GoldenDataset(cases=tuple(sorted(test_cases, key=lambda c: c.id)))
        dev_path = dev_ds.save_jsonl(out / "dev.jsonl")
        test_path = test_ds.save_jsonl(out / "test.jsonl")
        files_meta["dev"] = {
            "path": "dev.jsonl",
            "cases": len(dev_ds.cases),
            "sha256": sha256_file(dev_path),
        }
        files_meta["test"] = {
            "path": "test.jsonl",
            "cases": len(test_ds.cases),
            "sha256": sha256_file(test_path),
        }
    else:
        golden_path = resolved.save_jsonl(out / "golden.jsonl")
        files_meta["golden"] = {
            "path": "golden.jsonl",
            "cases": len(resolved.cases),
            "sha256": sha256_file(golden_path),
        }

    manifest = {
        "frozen": True,
        "schema_version": "2.0",
        "split": split or "single",
        "seed": seed,
        "dataset_sha256": resolved.content_sha256,
        "files": files_meta,
        "coverage": report["coverage"],
        "warnings": report["warnings"],
    }
    _atomic_write(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest
