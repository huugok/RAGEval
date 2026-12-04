# RAGEval / Ival

Agent-native RAG evaluation and benchmarking platform.

`Ival` lets coding agents (Claude Code, Codex, etc.) register a RAG system,
provide datasets with expected results, run experiments, compare configurations,
and receive structured, actionable feedback — all through JSON CLI or HTTP,
with no human intervention. The original RAG implementation remains in the repo
as the `local` reference adapter.

```bash
ival manifest
ival projects init acme --corpus datasets/golden/documents --language es
ival datasets synthesize acme --n 60 --dry-run
ival datasets review acme
ival datasets freeze acme --split 60/40 --seed 7
ival systems register --id ref --name "Reference" --kind local \
  --config-json '{"source_dir":"datasets/golden/documents"}'
ival sweep --matrix candidates.yaml --project acme --split dev --dry-run
ival sweep --matrix candidates.yaml --project acme --split dev --run-judge
```

See [docs/AGENT_INTERFACE.md](docs/AGENT_INTERFACE.md) for the full protocol and
[docs/PLATFORM_ARCHITECTURE.md](docs/PLATFORM_ARCHITECTURE.md) for the design.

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
