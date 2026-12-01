# RAGEval

Production-oriented Retrieval-Augmented Generation (RAG) system for Ival.

`RAGEval` is a Python library and HTTP service that ingests documents, builds a
hybrid (lexical + vector) index, retrieves and reranks evidence, and generates
grounded answers with traceable citations. It is designed to be measurable,
testable and provider-agnostic.

## Design goals

- **Retrieval quality first**: hybrid retrieval, dedicated reranking, explicit
  confidence thresholds and abstention.
- **Replaceable providers**: embeddings, rerankers and LLMs sit behind typed
  interfaces. The default configuration runs fully offline.
- **Reproducibility**: pinned dependencies via `uv.lock`, deterministic local
  providers, versioned golden evaluation datasets.
- **Traceability**: every answer cites chunk IDs and source documents; ingestion
  is content-hash based and idempotent.

## Quick start

```bash
uv sync --extra dev
uv run pytest
uv run rageval ingest ./datasets/golden/documents
uv run rageval query "¿Qué cubre la póliza?" --json
uv run rageval evaluate --dataset datasets/golden/queries.jsonl
uv run rageval benchmark --output reports/benchmark.json
uv run uvicorn rageval.api.app:app --reload
```

For a durable backend with PostgreSQL + pgvector:

```bash
uv sync --extra postgres
export RAG_STORAGE_BACKEND=postgres
export RAG_DATABASE_URL='postgresql://user:pass@host:5432/db'
uv run rageval ingest datasets/golden/documents
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the architecture,
[docs/ADR/](docs/ADR/) for decisions, and [docs/OPERATIONS.md](docs/OPERATIONS.md)
for deployment and operations.

## Repository layout

```
src/rageval/
  config.py       configuration (pydantic-settings)
  domain/         typed contracts and value objects
  ingestion/      connectors, parsing, deduplication, lifecycle
  processing/     structural and semantic chunking
  indexing/       embeddings, BM25, vector index, persistence
  retrieval/      lexical, semantic and hybrid strategies
  reranking/      candidate reranking providers
  generation/     context building, grounded answers, citations
  evaluation/     golden datasets, metrics, benchmark runner
  api/            FastAPI service
tests/            automated tests for every component
datasets/golden/  versioned evaluation corpus and queries
```

## Status

See [docs/ROADMAP.md](docs/ROADMAP.md) for the implementation roadmap and
acceptance criteria.
