# HTTP API Reference

Start the FastAPI server locally:

```bash
uv run rageval serve --host 127.0.0.1 --port 8000
```

> **Security Warning:** The HTTP server has **no built-in authentication or authorization**. Never bind to `0.0.0.0` on untrusted networks or expose it directly to the public internet. See [SECURITY.md](../SECURITY.md).

---

## 1. RAG Core Endpoints (`/`)

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Service health, public config summary, and index stats. |
| `POST` | `/query` | Answer a question (`{"query", "filters?", "top_k?", "mode?"}`). |
| `POST` | `/ingest` | Start an async background ingestion job (`{"source_dir", "prune?"}`). |
| `GET` | `/ingest/{job_id}` | Poll ingestion job status (`pending`, `running`, `completed`, `failed`). |
| `POST` | `/evaluate` | Run legacy `EvaluationRunner` (`{"dataset", "corpus_dir?", "top_k?", "mode?"}`). |
| `GET` | `/documents` | List indexed documents and chunk counts. |

---

## 2. Ival Platform Endpoints (`/v1/*`)

| Method | Path | Status | Description |
| --- | --- | --- | --- |
| `GET` | `/v1/manifest` | 200 | Machine-readable platform capabilities and endpoints. |
| `GET` | `/v1/systems` | 200 | List registered RAG systems. |
| `POST` | `/v1/systems` | 201 | Register a `local` or `http` RAG system. |
| `GET` | `/v1/systems/{system_id}/health` | 200 | Check system health. |
| `GET` | `/v1/datasets` | 200 | List registered datasets. |
| `POST` | `/v1/datasets` | 201 | Register a dataset JSONL file. |
| `GET` | `/v1/models` | 200 | List model profiles (`?role=&project_id=`). |
| `POST` | `/v1/models` | 201 | Register a `ModelProfile` (`id, role, spec, description, project_id, overwrite, check_env`). |
| `GET` | `/v1/models/{profile_id}` | 200 | Get a model profile (`?project_id=`). |
| `GET` | `/v1/experiments` | 200 | List recorded experiments. |
| `POST` | `/v1/experiments` | 201 | Run an experiment (supports `min_rerank_score`, `filters`, `models`, `comparison_mode`, `dry_run`). |
| `GET` | `/v1/experiments/{experiment_id}` | 200 | Retrieve persisted `ExperimentResult`. |
| `GET` | `/v1/experiments/{experiment_id}/feedback` | 200 | Retrieve structured `FeedbackReport`. |
| `POST` | `/v1/compare` | 200 | Paired comparison (`{"baseline_id", "candidate_id"}`). |
| `POST` | `/v1/judge/{experiment_id}` | 200 | Run LLM judge (`{"project_id?"}`). |
| `GET` | `/v1/experiments/{experiment_id}/judge` | 200 | Retrieve persisted judge report. |
| `GET` | `/v1/experiments/{experiment_id}/scorecard` | 200 | Build rubric scorecard (`?project_id=`). |
| `GET` | `/v1/leaderboard` | 200 | Rank experiments and Pareto frontier (`?project_id=`). |
| `POST` | `/v1/decide` | 200 | Deterministic winner/tie decision (`{"experiment_ids", "rubric_path?", "project_id?"}`). |

---

## 3. CLI vs. HTTP Parity

- **CLI-only operations:** `projects init|list`, `corpus ingest`, `datasets synthesize|validate|review|freeze|coverage|import-logs|migrate`, `diagnose`, `judge calibrate`, `sweep`, and `tui` are exposed via `ival` CLI and not yet mapped to `/v1/*` HTTP routes.
- **Model registration:** `POST /v1/models` accepts an explicit `ModelRegisterRequest` JSON body rather than `--preset`/`--extends`/`--from-file` CLI flags.
- **Interactive docs:** When the server is running locally, OpenAPI/Swagger docs are available at `http://127.0.0.1:8000/docs`.
