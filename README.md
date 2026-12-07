# RAGEval / Ival

**Agent-native RAG evaluation and benchmarking platform** with a modular reference RAG core.

RAGEval (`Ival`) lets developers and coding agents create versioned evaluation datasets, register local or external HTTP RAG systems, run reproducible experiments and parameter sweeps, diagnose retrieval/generation failures, and compare candidates statistically — all from a JSON-first CLI (`ival`) and HTTP API (`/v1/*`).

---

## Why Ival?

- **Agent-native JSON interface:** Every `ival` command (except the interactive `ival tui`) emits structured JSON to `stdout` and errors to `stderr`, with machine-discoverable capabilities via `ival manifest`.
- **Two-part architecture:**
  - **RAG Core (`rageval`):** A deterministic, offline-capable reference RAG pipeline (heading-aware chunking, BM25 + dense vector + RRF hybrid retrieval, reranking, grounded generation with citation validation and abstention).
  - **Ival Platform (`ival`):** Evaluates both the built-in `local` adapter and arbitrary external RAG systems via `http` adapters.
- **Fair & reproducible benchmarking:**
  - Immutable frozen `dev` / `test` dataset splits (`datasets/v1/`) with `gold_spans` and `required_facts`.
  - Comparison modes: `end_to_end`, `fixed_retrieval` (evidence fingerprints + disk cache to isolate LLM changes), and `gold_context`.
  - Model-aware experiment identity hashes, parameter sweeps (`ival sweep`), deterministic rubrics/gates, and paired bootstrap significance tests (`ival compare`).
- **Offline-first by default:** Runs end-to-end with zero API keys, zero external services, and zero Docker containers.

---

## 60-Second Quickstart (Zero API Keys)

Requires **Python 3.12+** and **[uv](https://docs.astral.sh/uv/)**.

```bash
git clone https://github.com/huugok/RAGEval.git
cd RAGEval

uv sync --all-groups
uv run ival --help
```

Run the self-contained offline quickstart (creates a project, synthesizes deterministic cases, freezes `dev`/`test` splits, registers the `local` reference RAG, runs a 3-way sweep, and prints the leaderboard):

```bash
bash examples/local_quickstart/run_quickstart.sh
```

To keep the generated workspace and inspect artifacts under `./.rageval-demo`:

```bash
RAGEVAL_HOME=./.rageval-demo bash examples/local_quickstart/run_quickstart.sh
RAGEVAL_HOME=./.rageval-demo uv run ival experiments list
```

---

## Three Ways to Run

| Mode | When to use | Requirements |
| --- | --- | --- |
| **Local Demo Mode** | Quickstart, CI, offline development, deterministic baselines | None (uses `hashing` embeddings, `lexical` reranker, `extractive` generator) |
| **External Provider Mode** | Benchmarking OpenAI, OpenRouter, Cohere, Ollama, or local cross-encoders | Set env vars referenced by `api_key_env` in [examples/models.example.yaml](examples/models.example.yaml); optional `--extra embeddings` for `sentence-transformers` |
| **Custom HTTP RAG Mode** | Evaluating your own RAG service | Expose `POST /retrieve` and `POST /generate` (see [examples/http_adapter/README.md](examples/http_adapter/README.md)) |

---

## Core CLI & API Overview

### Ival Platform CLI (`ival`)

- `ival manifest` — discover capabilities, endpoints, and exit codes.
- `ival projects init <id> --corpus <dir> --language es` — create an isolated project workspace.
- `ival datasets synthesize|validate|review|freeze <project>` — build and lock immutable `dev`/`test` splits.
- `ival systems register|list|health` — register `local` or `http` RAG systems.
- `ival models register|list|get` — manage reusable `ModelProfile` catalogs (`embedding`, `reranker`, `llm`, `judge`).
- `ival experiments run|list|get`, `ival feedback`, `ival diagnose` — run experiments and inspect structured diagnostics.
- `ival sweep --matrix <yaml> --project <id> --split dev` — evaluate configuration matrices with budget caps (`--max-cost-usd`) and `--dry-run`.
- `ival compare <baseline_id> <candidate_id>`, `ival scorecard`, `ival leaderboard`, `ival decide` — statistical comparison and gate-based selection.
- `ival judge run|get|calibrate` — optional LLM-as-a-judge scoring and human-label calibration.
- `ival tui [--print]` — interactive terminal UI or formatted snapshot.

### Reference RAG CLI (`rageval`) & HTTP Server

```bash
uv run rageval ingest ./datasets/golden/documents
uv run rageval query "¿Qué cubre la póliza?" --json
uv run rageval evaluate --dataset datasets/golden/queries.jsonl
uv run rageval benchmark --output reports/benchmark.json
uv run rageval serve --host 127.0.0.1 --port 8000
```

> **Security notice:** The FastAPI HTTP server (`/health`, `/query`, `/ingest`, `/evaluate`, `/documents`, and `/v1/*`) has **no built-in authentication**. Bind only to `127.0.0.1` for local use or place it behind an authenticated reverse proxy. See [SECURITY.md](SECURITY.md).

---

## Repository Layout

```text
src/rageval/
  config.py          Pydantic-settings configuration (RAG_* env vars)
  cli.py             Reference RAG CLI (`rageval`)
  ival_cli.py        Agent-native platform CLI (`ival`)
  domain/            Typed contracts (Document, Chunk, SearchHit, Answer, etc.)
  ingestion/         Filesystem connector, parsing, content-hash deduplication
  processing/        Heading-aware chunking
  indexing/          Embeddings, BM25 lexical index, NumPy vector index, JSON/Postgres stores
  retrieval/         Lexical, semantic, and hybrid RRF strategies
  reranking/         None, lexical, Cohere, local cross-encoder, and HTTP rerankers
  generation/        Context assembly, grounded citation validation, abstention
  evaluation/        Datasets (v1/v2), gold-span relevance, metrics, LLM judge, runner
  platform/          Projects, dataset factory, adapters (local/http), evidence cache,
                     model profiles, diagnostics, scoring, bootstrap stats, sweeps, TUI
  api/               FastAPI app (`/` core routes and `/v1/*` platform routes)
examples/            Zero-key quickstart, mock HTTP RAG server, model profile catalog
datasets/            Sample golden corpus & queries (`golden/`, `agent/`)
docs/                Architecture, ADRs, methodology, CLI/API references
tests/               Automated test suite (offline by default)
```

---

## Documentation

- [Getting Started](docs/GETTING_STARTED.md) — installation, Docker, and troubleshooting
- [Concepts](docs/CONCEPTS.md) — projects, frozen datasets, adapters, comparison modes, sweeps
- [Configuration](docs/CONFIGURATION.md) — environment variables, defaults, and secret handling
- [Integrations](docs/INTEGRATIONS.md) — HTTP RAG adapter contract and external model providers
- [CLI Reference](docs/CLI_REFERENCE.md) — all `ival` and `rageval` commands
- [HTTP API Reference](docs/API_REFERENCE.md) — `/` and `/v1/*` endpoints and parity notes
- [Evaluation Methodology](docs/EVALUATION_METHODOLOGY.md) — metrics, rubrics, calibration, statistics
- [Agent Interface](docs/AGENT_INTERFACE.md) — machine-first protocol for coding agents
- [Architecture](docs/ARCHITECTURE.md) & [Platform Architecture](docs/PLATFORM_ARCHITECTURE.md) & [ADRs](docs/ADR/)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

---

## License

Released under the [MIT License](LICENSE).
