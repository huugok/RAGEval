# Configuration Reference

RAGEval / Ival uses two complementary configuration layers:

1. **RAG Core runtime settings** (`rageval.config.Settings` via `pydantic-settings`), configured with `RAG_*` environment variables or a local `.env` file.
2. **Ival Platform workspace & profiles**, stored under `$RAGEVAL_HOME` (default: `./.rageval`) and configured per-project, per-system, or via reusable `ModelProfile` YAML files.

---

## 1. Platform Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `RAGEVAL_HOME` | `./.rageval` | Root directory for projects, registered systems, datasets, global model profiles, retrieval cache, and experiment runs/artifacts. |
| `RAGEVAL_TEST_DATABASE_URL` | *(unset)* | Optional PostgreSQL DSN used only by `tests/test_postgres.py`. |

### Workspace Directory Layout (`$RAGEVAL_HOME`)

```text
$RAGEVAL_HOME/
  projects/<project_id>/
    project.yaml
    corpus/manifest.json
    datasets/candidates.jsonl
    datasets/v1/{dev.jsonl, test.jsonl, manifest.json}
    rubric/v1.yaml
    models.yaml
    reports/
  systems/<system_id>.json
  datasets/<dataset_id>.json
  models/<profile_id>.yaml        # or models/models.yaml
  cache/retrieval/
  runs/<experiment_id>/
    result.json
    trace.jsonl
    feedback.json
```

---

## 2. RAG Core Settings (`RAG_*`)

All `RAG_*` variables map to `rageval.config.Settings` (`src/rageval/config.py`). Values are validated at startup.

### Environment & Logging

| Variable | Default | Constraints | Description |
| --- | --- | --- | --- |
| `RAG_ENV` | `local` | string | Environment label included in logs and `/health`. |
| `RAG_LOG_LEVEL` | `INFO` | string | Python/structlog log level. |
| `RAG_LOG_JSON` | `true` | bool | Emit JSON logs (`true`) or console-formatted logs (`false`). |

### Storage

| Variable | Default | Constraints | Description |
| --- | --- | --- | --- |
| `RAG_STORAGE_BACKEND` | `json` | `memory \| json \| postgres` | Index persistence backend. |
| `RAG_INDEX_DIR` | `./data/index` | path | Directory for JSON index snapshots. |
| `RAG_INDEX_NAME` | `default` | string | Snapshot filename stem (`<dir>/<name>.json`). |
| `RAG_DATABASE_URL` | `""` | required if `postgres` | PostgreSQL + pgvector DSN. |

### Chunking

| Variable | Default | Constraints | Description |
| --- | --- | --- | --- |
| `RAG_CHUNK_SIZE` | `900` | `>= 1` | Target maximum chunk characters. |
| `RAG_CHUNK_OVERLAP` | `150` | `>= 0` and `< chunk_size` | Overlap between adjacent chunks. |
| `RAG_MIN_CHUNK_CHARS` | `80` | `>= 0` | Minimum chunk size threshold. |

### Embeddings

| Variable | Default | Constraints | Description |
| --- | --- | --- | --- |
| `RAG_EMBEDDING_PROVIDER` | `hashing` | `hashing \| sentence-transformers \| openai-compatible` | Embedding backend. |
| `RAG_EMBEDDING_DIM` | `384` | `>= 8` for `hashing` | Vector dimensionality. |
| `RAG_EMBEDDING_MODEL` | `local-hashing-v1` | string | Model identifier stored in index manifest. |
| `RAG_EMBEDDING_BASE_URL` | `""` | required if `openai-compatible` | OpenAI-compatible embeddings endpoint base URL. |
| `RAG_EMBEDDING_API_KEY` | `""` | secret | Bearer token for `openai-compatible` embeddings. |
| `RAG_EMBEDDING_MODEL_NAME` | `""` | string | Remote model name override. |
| `RAG_EMBEDDING_BATCH_SIZE` | `64` | int | Batch size for embedding requests. |

### Retrieval

| Variable | Default | Constraints | Description |
| --- | --- | --- | --- |
| `RAG_RETRIEVAL_MODE` | `hybrid` | `lexical \| semantic \| hybrid` | Retrieval strategy. |
| `RAG_TOP_K` | `10` | `>= 1` | Final number of retrieved hits. |
| `RAG_CANDIDATE_K` | `30` | `>= top_k` | Candidate pool size before fusion/reranking. |
| `RAG_HYBRID_ALPHA` | `0.5` | `0.0 .. 1.0` | Semantic weight in RRF (`1 - alpha` lexical). |
| `RAG_RRF_K` | `60` | `>= 1` | Reciprocal Rank Fusion smoothing constant. |

### Reranking

| Variable | Default | Constraints | Description |
| --- | --- | --- | --- |
| `RAG_RERANKER_PROVIDER` | `lexical` | `none \| lexical \| cohere \| cross_encoder \| http` | Reranker backend. |
| `RAG_RERANKER_MODEL` | `""` | string | Model name for `cohere`, `cross_encoder`, or `http`. |
| `RAG_RERANKER_BASE_URL` | `""` | required if `http` | Custom HTTP reranker endpoint. |
| `RAG_RERANKER_API_KEY` | `""` | required if `cohere` | Bearer key for Cohere or HTTP reranker. |
| `RAG_RERANKER_TOP_N` | `5` | `>= 1` | Number of evidence items kept after reranking. |
| `RAG_MIN_RERANK_SCORE` | `0.0` | `0.0 .. 1.0` | Minimum rerank score threshold. |

### Generation

| Variable | Default | Constraints | Description |
| --- | --- | --- | --- |
| `RAG_LLM_PROVIDER` | `extractive` | `extractive \| openai-compatible` | Answer generation backend. |
| `RAG_LLM_BASE_URL` | `""` | required if `openai-compatible` | OpenAI-compatible chat completions base URL. |
| `RAG_LLM_API_KEY` | `""` | secret | Bearer token for `openai-compatible` generation. |
| `RAG_LLM_MODEL` | `""` | string | Chat model identifier. |
| `RAG_LLM_TEMPERATURE` | `0.0` | `0.0 .. 1.0` or `null` | Sampling temperature. |
| `RAG_LLM_MAX_TOKENS` | `0` | `>= 0` | Max completion tokens (`0` = provider default). |
| `RAG_LLM_RETRIES` | `0` | `0 .. 5` | Retry attempts on transient provider errors. |
| `RAG_LLM_INPUT_PRICE_PER_1K` | `0.0` | `>= 0.0` | Input token price (USD per 1k tokens). |
| `RAG_LLM_OUTPUT_PRICE_PER_1K` | `0.0` | `>= 0.0` | Output token price (USD per 1k tokens). |
| `RAG_MIN_CONFIDENCE` | `0.25` | `0.0 .. 1.0` | Minimum confidence before abstaining. |
| `RAG_MAX_CONTEXT_CHARS` | `6000` | int | Maximum character budget for assembled context. |
| `RAG_MAX_SENTENCES_PER_ANSWER` | `4` | int | Maximum sentences returned by extractive generator. |
| `RAG_CONFLICT_MARGIN` | `0.08` | float | Score delta threshold for conflicting-evidence abstention. |

---

## 3. Secret Handling Guarantees

- **No raw secrets in specs:** `SystemSpec` and `ModelSpec` reject inline `api_key`, `password`, `token`, `secret`, or `authorization` fields as well as URLs containing embedded `user:pass@` credentials.
- **Indirection via `api_key_env`:** External models and HTTP adapters store only the *name* of the environment variable (e.g. `OPENAI_API_KEY`), never its value.
- **Scrubbed logs & artifacts:** `Settings.public_dict()` excludes all secret fields, `structlog` redacts sensitive keys (`api_key`, `authorization`, `password`, `token`, `secret`), and `HTTPSystemAdapter._public_model_spec()` strips `api_key_env` before sending payloads to external systems.
- **Evaluation budgets:** `ival datasets synthesize --max-cost-usd` and `ival sweep --max-cost-usd` enforce hard spend caps before/during runs and support `--dry-run` cost estimation.
