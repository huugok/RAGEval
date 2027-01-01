# Core Concepts

## RAG Core vs. Ival Platform

RAGEval contains two layers:

1. **RAG Core (`rageval`):** A complete modular RAG implementation (ingestion, heading-aware chunking, BM25 + vector + RRF hybrid retrieval, reranking, and grounded answer generation with citation checks and abstention).
2. **Ival Platform (`ival`):** An evaluation and benchmarking harness that treats RAG Core (`kind: local`) and external HTTP RAG services (`kind: http`) uniformly behind a typed adapter contract.

## Projects

A **project** (`ival projects init <id> --corpus <dir> --language <lang>`) creates an isolated workspace under `$RAGEVAL_HOME/projects/<id>/` with its own corpus manifest, candidate dataset, immutable frozen `dev`/`test` splits, scoring rubric (`rubric/v1.yaml`), project model catalog (`models.yaml`), and reports.

## Datasets (v1 and v2) and Freezing

- **v1 (`queries.jsonl`):** Legacy format using `relevant_sources`, `relevant_keywords`, and `expected_facts`. Can be migrated via `ival datasets migrate`.
- **v2 (`datasets/v1/dev.jsonl`, `test.jsonl`):** Stores exact `gold_spans` (`document_id`, `start`, `end`, `text`), `reference_answer`, and typed `required_facts` (`amount`, `date`, `entity`, `condition`, `step`).
- **Curation lifecycle:** `synthesize` -> `validate` -> `review` -> `freeze`. Freezing requires zero pending reviews, writes stratified `dev` and `test` splits with SHA-256 hashes, and refuses to overwrite an already-frozen split.

## Systems & Adapters

- **`local` adapter:** Wraps `RAGPipeline` and applies per-experiment retrieval, reranker, embedding, and LLM `ModelSpec` overrides.
- **`http` adapter:** Calls external `retrieve_url`, `generate_url`, and optional `health_url` JSON endpoints. Systems supporting model overrides must declare `--capability model_override`.

## Model Profiles

Reusable model configurations (`ModelProfile`) for `embedding`, `reranker`, `llm`, and `judge` roles. Profiles support provider presets (`openai`, `openrouter`, `ollama`, `cohere`, `hashing`, `extractive`, `cross_encoder`, `claude-cli`), inheritance (`extends`), and lightweight overrides (e.g., changing `dimensions` or `effort`). Secrets are referenced only by env var name (`api_key_env`).

## Comparison Modes

- **`end_to_end`:** Full retrieval + reranking + generation pipeline.
- **`fixed_retrieval`:** Reuses cached retrieval evidence from a `retrieval_system_id` (keyed by dataset hash, `top_k`, and retrieval fingerprint) so LLM/prompt changes can be compared with zero retrieval variance.
- **`gold_context`:** Passes `gold_spans` directly to the generator as an upper-bound oracle.

## Experiments, Identity & Reproducibility

Each experiment receives a deterministic 16-character `experiment_id` derived from the SHA-256 of the canonical `ExperimentConfig` JSON payload (`ExperimentStore` never overwrites an existing `experiment_id`).

| Included in `experiment_id` | Purpose |
| --- | --- |
| `system_id`, `system_version` | Identifies the evaluated RAG system and version |
| `dataset_id`, `dataset_checksum` | Binds the run to the exact dataset bytes |
| `models` (`llm`, `embedding`, `reranker`, `judge`, `judges`, `prompt_hash`, `judge_hash`, `rubric_hash`) | Captures every model spec, prompt template, and rubric hash |
| `top_k`, `gold_span_overlap`, `comparison_mode`, `retrieval_system_id`, `retrieval_mode`, `reranker`, `alpha`, `min_rerank_score`, `repetitions`, `filters` (sorted keys) | Captures all retrieval, generation, and evaluation parameters |
| `code_version`, `git_sha` | Tracks the code revision (`code_revision()` when omitted) |

- **Excluded field:** `dataset_version` (human label) is excluded so relabeling without content changes does not invalidate identity; `dataset_checksum` is authoritative.
- **Deterministic tests:** Pass an explicit `git_sha` on `ExperimentConfig` to isolate reproducible test runs from the live repository `HEAD`.

## Sweeps & Pareto Selection

`ival sweep` evaluates a matrix of configurations (retrieval modes, rerankers, embeddings/dimensions, LLMs/effort) against a frozen split, enforces `--max-cost-usd` budgets, builds a rubric-weighted `leaderboard` with hard gates, marks the Pareto frontier (`score`, `cost_per_query_usd`, `latency_p95_ms`), and emits a deterministic `decision.json`.
