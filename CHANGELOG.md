# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Open Source release packaging: PEP 735 `[dependency-groups]`, `embeddings` optional extra, package classifiers and project URLs, `.dockerignore`, `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`.
- Self-contained offline quickstart (`examples/local_quickstart/`) and runnable mock HTTP RAG server (`examples/http_adapter/`), plus `examples/models.example.yaml`.
- Comprehensive documentation in `docs/` (`GETTING_STARTED.md`, `CONCEPTS.md`, `CONFIGURATION.md`, `INTEGRATIONS.md`, `CLI_REFERENCE.md`, `API_REFERENCE.md`, `EVALUATION_METHODOLOGY.md`).
- GitHub Actions CI (`lint`, `test` on Python 3.12/3.13, `build-and-smoke`), draft release workflow, and issue/PR templates.
- Reusable `ModelProfile` catalog (`ival models register|list|get`, `POST/GET /v1/models`) with presets (`openai`, `openrouter`, `ollama`, `cohere`, `hashing`, `extractive`, `cross_encoder`, `claude-cli`), inheritance (`extends`), and dimension/effort overrides.
- Zero-dependency terminal UI (`ival tui` with interactive `curses` mode and `--print` snapshot mode).

### Removed
- Removed optional PostgreSQL (`psycopg`) storage backend, FastAPI/Uvicorn HTTP server (`rageval.api`, `rageval serve`), and Docker files to keep RAGEval focused on local CLI development and evaluation.

### Fixed
- Deterministic citation ordering in `GroundedGenerator._citations`.
- Guarded `curses` import in `tui.py` for Windows and minimal environments.
- Security hardening: rejected reserved `models` global profile ID, prevented leading-`-` CLI option injection in `ClaudeCLIJudgeExecutor`, blocked corpus symlink escapes outside the corpus root, and validated `http`/`https` schemes and disallowed embedded credentials in `HTTPSystemAdapter`.

## [0.1.0] - 2026-12-04

### Added
- **RAG Core (`rageval`):** Heading-aware chunking, content-hash idempotent ingestion, BM25 + dense vector + RRF hybrid retrieval, lexical/Cohere/cross-encoder/HTTP rerankers, grounded answer generation with citation validation and abstention, JSON and PostgreSQL/pgvector storage backends.
- **Ival Platform (`ival`):** Isolated project workspaces, v2 golden datasets with `gold_spans` and `required_facts`, deterministic and LLM-assisted dataset synthesis, validation, review, and immutable `dev`/`test` freezing.
- **Evaluation & Benchmarking:** `end_to_end`, `fixed_retrieval` (with disk-cached evidence fingerprints), and `gold_context` modes; deterministic scoring, gates, leaderboard, Pareto frontier, paired bootstrap comparisons (`ival compare`), parameter sweeps (`ival sweep`), and LLM judge calibration (`ival judge calibrate`).
- **Interfaces:** JSON-first `ival` CLI, `rageval` CLI, and FastAPI HTTP service (`/` and `/v1/*`).
