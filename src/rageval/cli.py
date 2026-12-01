"""Command-line interface for ingestion, querying, evaluation and serving."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from rageval.config import Settings, get_settings
from rageval.evaluation import Benchmark, EvaluationRunner, GoldenDataset
from rageval.generation import RAGPipeline
from rageval.logging import bind_request_id, configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rageval", description="RAG Ival CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="ingest and index a directory of documents")
    ingest.add_argument("source_dir")
    ingest.add_argument("--prune", action="store_true", help="delete documents no longer present")

    query = sub.add_parser("query", help="answer a question with citations")
    query.add_argument("question")
    query.add_argument("--json", action="store_true", dest="as_json")
    query.add_argument("--mode", choices=["lexical", "semantic", "hybrid"])
    query.add_argument("--top-k", type=int)

    evaluate = sub.add_parser("evaluate", help="run the golden dataset")
    evaluate.add_argument("--dataset", default="datasets/golden/queries.jsonl")
    evaluate.add_argument("--corpus", default="datasets/golden/documents")
    evaluate.add_argument("--top-k", type=int)
    evaluate.add_argument("--output", default="")

    benchmark = sub.add_parser("benchmark", help="compare retrieval configurations")
    benchmark.add_argument("--dataset", default="datasets/golden/queries.jsonl")
    benchmark.add_argument("--corpus", default="datasets/golden/documents")
    benchmark.add_argument("--top-k", type=int)
    benchmark.add_argument("--output", default="")

    serve = sub.add_parser("serve", help="start the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings: Settings = get_settings()
    configure_logging(settings)

    if args.command == "serve":
        import uvicorn

        uvicorn.run("rageval.api.app:app", host=args.host, port=args.port)
        return 0

    pipeline = RAGPipeline(settings)

    if args.command == "ingest":
        report, stats = asyncio.run(pipeline.ingest(args.source_dir, prune=args.prune))
        print(
            json.dumps(
                {
                    "processed": report.processed,
                    "errors": report.errors,
                    "outcomes": [item.model_dump() for item in report.outcomes],
                    "index": stats.model_dump(),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "query":
        bind_request_id("cli")
        answer = pipeline.answer(args.question, top_k=args.top_k, mode=args.mode)
        if args.as_json:
            print(answer.model_dump_json(indent=2, ensure_ascii=False))
        else:
            print(answer.text)
            for citation in answer.citations:
                print(f"  [{citation.chunk_id}] {citation.source_uri}")
            if answer.abstained:
                print(f"  (abstención: {answer.abstention_reason})")
        return 0

    if args.command == "evaluate":
        dataset = GoldenDataset.load(args.dataset)
        evaluation = EvaluationRunner(settings, top_k=args.top_k).evaluate(dataset, args.corpus)
        payload = evaluation.model_dump(mode="json", exclude={"cases"})
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(evaluation.model_dump_json(indent=2), encoding="utf-8")
        return 0

    if args.command == "benchmark":
        dataset = GoldenDataset.load(args.dataset)
        results = Benchmark(settings, dataset, args.corpus, top_k=args.top_k).run()
        summary = Benchmark.summary(results)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(
                json.dumps([item.model_dump() for item in results], indent=2), encoding="utf-8"
            )
        return 0

    print(f"unknown command: {args.command}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
