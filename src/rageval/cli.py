"""Machine-first JSON CLI for RAGEval.

All commands emit JSON to stdout (except ``answers prepare --format md`` without
``--output``) and structured JSON errors to stderr.
Exit codes: 0 success, 2 validation error, 3 runtime error, 4 not found.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rageval import __version__
from rageval.answers import (
    import_answer_reviews,
    load_answer_reviews,
    prepare_answer_review,
    render_answer_bundle_markdown,
)
from rageval.compare import compare_reports
from rageval.corpus import inspect_corpus
from rageval.dataset import coverage_report, freeze_dataset, validate_dataset
from rageval.errors import (
    EXIT_NOT_FOUND,
    EXIT_RUNTIME,
    EXIT_SUCCESS,
    EXIT_VALIDATION,
    NotFoundError,
    RAGEvalError,
    ValidationError,
)
from rageval.evaluator import evaluate_run, render_report_markdown
from rageval.models import (
    AnswerReview,
    EvaluationReport,
    GoldenCase,
    GoldenDataset,
    RunEntry,
    load_run_entries,
)


def _emit(payload: Any, code: int = EXIT_SUCCESS) -> int:
    stream = sys.stderr if code else sys.stdout
    print(json.dumps(payload, ensure_ascii=False, default=str), file=stream)
    return code


def _write_json(path: str | Path, payload: Any) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return dest


def _load_report(path: str | Path) -> EvaluationReport:
    source = Path(path)
    if not source.is_file():
        raise NotFoundError(
            f"evaluation report not found: {source}",
            "run 'rageval evaluate --output <report.json>' first",
        )
    try:
        return EvaluationReport.model_validate_json(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValidationError(f"invalid evaluation report {source}: {exc}") from exc


def _parse_ks(raw: str) -> list[int]:
    try:
        ks = [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise ValidationError(
            f"invalid --k value '{raw}'",
            "provide comma-separated positive integers, e.g. --k 1,3,5,10",
        ) from exc
    if not ks or any(k < 1 for k in ks):
        raise ValidationError("all K values must be positive integers")
    return ks


def _manifest_payload() -> dict[str, Any]:
    return {
        "name": "rageval",
        "version": __version__,
        "schema_version": "2.0",
        "description": (
            "Lightweight, zero-API-key RAG evaluation toolkit for coding agents: "
            "golden dataset validation, chunking-independent retrieval & reranking metrics, "
            "paired bootstrap A/B comparison, and delegated answer review."
        ),
        "workflow": [
            (
                "1. rageval corpus inspect <corpus_dir> — inspect docs & passages "
                "to draft golden cases"
            ),
            (
                "2. rageval dataset validate <golden.jsonl> --corpus <corpus_dir> "
                "--resolve-offsets --output <resolved.jsonl>"
            ),
            (
                "3. rageval dataset freeze <resolved.jsonl> --corpus <corpus_dir> "
                "--output <frozen_dir> [--split 60/40]"
            ),
            (
                "4. Run your RAG pipeline to emit results.jsonl "
                "(case_id, retrieved, optional reranked, optional answer)"
            ),
            (
                "5. rageval evaluate --dataset <golden.jsonl> --run <results.jsonl> "
                "--output <report.json> [--md <report.md>]"
            ),
            (
                "6. rageval compare <baseline_report.json> <candidate_report.json> — "
                "paired bootstrap A/B test"
            ),
            (
                "7. rageval answers prepare --dataset <golden.jsonl> --run <results.jsonl> "
                "--format md — review answers with your coding model"
            ),
            (
                "8. rageval answers import --report <report.json> --reviews <reviews.jsonl> "
                "--output <report.json>"
            ),
        ],
        "schemas": {
            "GoldenCase": GoldenCase.model_json_schema(),
            "RunEntry": RunEntry.model_json_schema(),
            "AnswerReview": AnswerReview.model_json_schema(),
        },
        "exit_codes": {
            "success": EXIT_SUCCESS,
            "validation_error": EXIT_VALIDATION,
            "runtime_error": EXIT_RUNTIME,
            "not_found": EXIT_NOT_FOUND,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rageval",
        description="Lightweight, zero-API-key RAG evaluation toolkit for coding agents",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("manifest", help="print machine-readable capabilities, workflow, and schemas")

    corpus = sub.add_parser("corpus", help="inspect documentation corpus for dataset creation")
    corpus_sub = corpus.add_subparsers(dest="action", required=True)
    corpus_inspect = corpus_sub.add_parser(
        "inspect", help="list corpus documents, hashes, and passages with offsets"
    )
    corpus_inspect.add_argument("corpus_dir", help="path to documentation directory or file")
    corpus_inspect.add_argument("--doc", default="", help="filter to a specific document_id")
    corpus_inspect.add_argument("--max-passages", type=int, default=50)
    corpus_inspect.add_argument("--min-chars", type=int, default=20)

    dataset = sub.add_parser("dataset", help="validate, analyze coverage, and freeze golden sets")
    ds_sub = dataset.add_subparsers(dest="action", required=True)

    ds_validate = ds_sub.add_parser("validate", help="validate golden dataset against corpus")
    ds_validate.add_argument("dataset", help="path to golden dataset JSONL")
    ds_validate.add_argument("--corpus", required=True, help="path to corpus directory")
    ds_validate.add_argument(
        "--resolve-offsets",
        action="store_true",
        help="locate exact character offsets for literal excerpts",
    )
    ds_validate.add_argument(
        "--output",
        default="",
        help="write resolved JSONL dataset to this path (requires valid dataset)",
    )
    ds_validate.add_argument(
        "--strict",
        action="store_true",
        help="exit with code 2 if validation reports any errors",
    )

    ds_coverage = ds_sub.add_parser("coverage", help="report document and taxonomy coverage")
    ds_coverage.add_argument("dataset", help="path to golden dataset JSONL")
    ds_coverage.add_argument("--corpus", required=True, help="path to corpus directory")

    ds_freeze = ds_sub.add_parser(
        "freeze", help="validate, resolve offsets, and write an immutable frozen dataset"
    )
    ds_freeze.add_argument("dataset", help="path to golden dataset JSONL")
    ds_freeze.add_argument("--corpus", required=True, help="path to corpus directory")
    ds_freeze.add_argument("--output", required=True, help="target directory for frozen dataset")
    ds_freeze.add_argument(
        "--split",
        default="",
        help="optional stratified dev/test split ratio, e.g. 60/40",
    )
    ds_freeze.add_argument("--seed", type=int, default=7)

    evaluate = sub.add_parser(
        "evaluate", help="measure retrieval and reranking metrics over a RAG run JSONL"
    )
    evaluate.add_argument("--dataset", required=True, help="path to golden dataset JSONL")
    evaluate.add_argument("--run", required=True, help="path to RAG run results JSONL")
    evaluate.add_argument(
        "--corpus",
        default="",
        help="optional corpus directory (required if gold_spans use offsets without text)",
    )
    evaluate.add_argument(
        "--k",
        default="1,3,5,10",
        help="comma-separated cutoffs for @K metrics (default: 1,3,5,10)",
    )
    evaluate.add_argument(
        "--overlap",
        type=float,
        default=0.6,
        help="normalized span overlap threshold in (0, 1] (default: 0.6)",
    )
    evaluate.add_argument("--output", default="", help="save full EvaluationReport JSON to file")
    evaluate.add_argument("--md", default="", help="also save a concise Markdown summary to file")

    compare = sub.add_parser(
        "compare", help="paired bootstrap A/B comparison between two evaluation reports"
    )
    compare.add_argument("baseline", help="path to baseline EvaluationReport JSON")
    compare.add_argument("candidate", help="path to candidate EvaluationReport JSON")
    compare.add_argument(
        "--min-effect",
        type=float,
        default=0.02,
        help="minimum practical delta to declare improved/regressed (default: 0.02)",
    )
    compare.add_argument("--seed", type=int, default=7)
    compare.add_argument("--output", default="", help="save ComparisonReport JSON to file")

    answers = sub.add_parser(
        "answers",
        help="delegate answer writing evaluation to the developer's coding model",
    )
    ans_sub = answers.add_subparsers(dest="action", required=True)

    ans_prepare = ans_sub.add_parser(
        "prepare",
        help="package questions, gold excerpts, context, and answers for coding-model review",
    )
    ans_prepare.add_argument("--dataset", required=True, help="path to golden dataset JSONL")
    ans_prepare.add_argument("--run", required=True, help="path to RAG run results JSONL")
    ans_prepare.add_argument("--corpus", default="", help="optional corpus directory")
    ans_prepare.add_argument("--overlap", type=float, default=0.6)
    ans_prepare.add_argument("--max-context", type=int, default=5)
    ans_prepare.add_argument("--format", choices=["json", "md"], default="json")
    ans_prepare.add_argument("--output", default="", help="write review bundle to file")

    ans_import = ans_sub.add_parser(
        "import",
        help="merge coding-model answer reviews (JSONL) into an EvaluationReport",
    )
    ans_import.add_argument("--report", required=True, help="path to EvaluationReport JSON")
    ans_import.add_argument("--reviews", required=True, help="path to AnswerReview JSONL")
    ans_import.add_argument("--output", default="", help="save updated EvaluationReport JSON")
    ans_import.add_argument("--md", default="", help="also save updated Markdown summary")

    return parser


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "manifest":
        return _emit(_manifest_payload())

    if args.command == "corpus" and args.action == "inspect":
        payload = inspect_corpus(
            args.corpus_dir,
            doc_id=args.doc,
            max_passages=args.max_passages,
            min_chars=args.min_chars,
        )
        return _emit(payload)

    if args.command == "dataset":
        if args.action == "validate":
            ds = GoldenDataset.load(args.dataset)
            report, resolved = validate_dataset(
                ds, args.corpus, resolve_offsets=args.resolve_offsets
            )
            if args.output:
                if not report["valid"]:
                    raise ValidationError(
                        f"refusing to write '{args.output}' because dataset has "
                        f"{report['error_count']} error(s)",
                        "fix validation errors before saving resolved output",
                    )
                resolved.save_jsonl(args.output)
                report["written_to"] = str(args.output)
            if args.strict and not report["valid"]:
                print(json.dumps(report, ensure_ascii=False, default=str), file=sys.stdout)
                return EXIT_VALIDATION
            return _emit(report)

        if args.action == "coverage":
            ds = GoldenDataset.load(args.dataset)
            return _emit(coverage_report(ds, args.corpus))

        if args.action == "freeze":
            ds = GoldenDataset.load(args.dataset)
            manifest = freeze_dataset(
                ds,
                args.corpus,
                args.output,
                split=args.split,
                seed=args.seed,
            )
            return _emit(manifest)

    if args.command == "evaluate":
        ds = GoldenDataset.load(args.dataset)
        entries = load_run_entries(args.run)
        report_obj = evaluate_run(
            ds,
            entries,
            corpus_dir=args.corpus or None,
            ks=_parse_ks(args.k),
            overlap_threshold=args.overlap,
        )
        data = report_obj.model_dump()
        if args.output:
            _write_json(args.output, data)
        if args.md:
            md_path = Path(args.md)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(render_report_markdown(report_obj), encoding="utf-8")
        return _emit(data)

    if args.command == "compare":
        base = _load_report(args.baseline)
        cand = _load_report(args.candidate)
        diff = compare_reports(base, cand, min_effect=args.min_effect, seed=args.seed)
        data = diff.model_dump()
        if args.output:
            _write_json(args.output, data)
        return _emit(data)

    if args.command == "answers":
        if args.action == "prepare":
            ds = GoldenDataset.load(args.dataset)
            entries = load_run_entries(args.run)
            bundle = prepare_answer_review(
                ds,
                entries,
                corpus_dir=args.corpus or None,
                overlap_threshold=args.overlap,
                max_context=args.max_context,
            )
            if args.format == "md":
                md_text = render_answer_bundle_markdown(bundle)
                if args.output:
                    out = Path(args.output)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(md_text, encoding="utf-8")
                    return _emit(
                        {
                            "written_to": str(out),
                            "format": "md",
                            "total_items": bundle.total_items,
                        }
                    )
                print(md_text, end="", file=sys.stdout)
                return EXIT_SUCCESS
            data = bundle.model_dump()
            if args.output:
                _write_json(args.output, data)
            return _emit(data)

        if args.action == "import":
            report_obj = _load_report(args.report)
            reviews = load_answer_reviews(args.reviews)
            updated = import_answer_reviews(report_obj, reviews)
            data = updated.model_dump()
            if args.output:
                _write_json(args.output, data)
            if args.md:
                md_path = Path(args.md)
                md_path.parent.mkdir(parents=True, exist_ok=True)
                md_path.write_text(render_report_markdown(updated), encoding="utf-8")
            return _emit(data)

    raise ValidationError(f"unsupported command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_VALIDATION
        return EXIT_SUCCESS if code == 0 else EXIT_VALIDATION

    try:
        return _dispatch(args)
    except RAGEvalError as exc:
        return _emit(exc.to_dict(), code=exc.exit_code)
    except Exception as exc:  # pragma: no cover - defensive boundary
        return _emit(
            {"code": "runtime_error", "message": str(exc)},
            code=EXIT_RUNTIME,
        )


if __name__ == "__main__":
    raise SystemExit(main())
