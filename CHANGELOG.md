# Changelog

All notable changes to this project will be documented in the following format based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2027-01-01

### Changed
- **Complete architectural simplification around the developer's coding model:**
  - Consolidated into a single JSON-first CLI (`rageval`) with a single runtime dependency (`pydantic`).
  - Delegated golden dataset authoring and answer prose evaluation to the developer's own coding agent/model via `rageval corpus inspect`, `rageval dataset validate --resolve-offsets`, `rageval answers prepare`, `rageval answers import`, and a dedicated agent skill (`skills/rageval/SKILL.md`).
  - Focused measurement strictly on stack-agnostic, chunking-independent Retrieval & Reranking evaluation from `results.jsonl` files (`Span Recall@K`, `Hit@K`, `Full Coverage@K`, `MRR`, document-aware ideal `nDCG@K`, `Precision@K`, pre- vs post-rerank deltas, `lost_in_rerank` detection, deterministic diagnostics, and stdlib paired bootstrap `rageval compare`).
  - Added retrieval-vs-generation root-cause attribution when importing coding-model answer reviews.

### Removed
- Removed internal LLM judge executors, external LLM API dataset synthesizers, `ModelProfile` registry, parameter sweeps (`ival sweep`), `ival` CLI, `curses` TUI, HTTP adapters, and the embedded reference RAG core (`ingestion/`, `processing/`, `indexing/`, `retrieval/`, `reranking/`, `generation/`).
- Removed `numpy`, `httpx`, `pyyaml`, `structlog`, and `pydantic-settings` runtime dependencies.

## [0.1.0] - 2026-12-04

### Added
- Initial RAG Core (`rageval`) and Ival Platform (`ival`) prototype.
