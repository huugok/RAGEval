# Operations

## Agent-native platform (primary interface)

```bash
ival manifest                         # capability document for agents
ival systems register --id ref --name "Reference" --kind local \
  --config-json '{"source_dir":"datasets/golden/documents"}'
ival datasets register datasets/agent/workflows.jsonl --id workflows
ival experiments run --system ref --dataset workflows --top-k 10
ival feedback <experiment_id>         # findings + recommended actions
ival compare <baseline> <candidate>   # direction-aware metric diff
```

Equivalent HTTP endpoints live under `/v1/*`. Every command returns JSON and
uses exit codes `0/2/3/4` for success/validation/runtime/not-found. Artifacts
are written to `$RAGEVAL_HOME/runs/<experiment_id>/` (`result.json`,
`trace.jsonl`, `feedback.json`). `RAGEVAL_HOME` defaults to `./.rageval`.

External systems are registered as `kind: http` with `retrieve_url`,
`generate_url` and an optional `api_key_env`; credentials are never stored in
the registry. See `docs/AGENT_INTERFACE.md` for request/response schemas.

## Reproducible setup

```bash
uv sync --extra dev --extra postgres
uv run pytest
```

`uv.lock` pins every dependency. Python 3.12+ is required.

Configuration is read from `RAG_*` environment variables (see `.env.example`).
Settings are validated at startup: incompatible combinations fail fast rather
than degrading answer quality.

## Local workflow

```bash
# Index the golden corpus (incremental; unchanged documents are skipped)
uv run rageval ingest datasets/golden/documents --prune

# Ask a question with inline citations
uv run rageval query "¿Cuál es el límite de comida?" --json

# Evaluate and write a report
uv run rageval evaluate --top-k 10 --output reports/evaluation.json

# Compare retrieval configurations
uv run rageval benchmark --output reports/benchmark.json
```

With the default `json` backend the snapshot is written atomically to
`./data/index/default.json`. Deleting that file forces a full rebuild.

## HTTP service

```bash
uv run uvicorn rageval.api.app:app --host 127.0.0.1 --port 8000
```

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | status, non-secret config, index statistics |
| `/query` | POST | grounded answer with citations; accepts `top_k`, `mode`, `filters` |
| `/ingest` | POST | starts a background ingestion job, returns `job_id` |
| `/ingest/{job_id}` | GET | job status and result |
| `/evaluate` | POST | runs the golden dataset, returns the full report |
| `/documents` | GET | indexed documents, versions and chunk counts |

The service binds to localhost by default and has **no authentication**.
In any shared environment, place it behind an authenticated reverse proxy,
restrict network access and terminate TLS there.

## Docker

```bash
docker compose build
docker compose up -d api
curl http://127.0.0.1:8000/health

# Optional Postgres/pgvector profile
docker compose --profile postgres up -d postgres
```

The image installs the `postgres` extra so both storage backends are available.

## PostgreSQL backend

Set `RAG_STORAGE_BACKEND=postgres` and `RAG_DATABASE_URL=postgresql://...`.
`PostgresIndexStore.load()` creates the schema defined in `deploy/schema.sql`
(`rag_documents`, `rag_chunks`, `rag_embeddings`, `rag_index_meta`) and validates
the stored manifest against the active embedding provider.

Ingestion writes documents and chunks transactionally; `save()` persists
embeddings and the manifest. Vectors use the pgvector `vector` type with no
fixed dimension, so changing embedding models is detected by the manifest check
before any query is served.

Current limitation: similarity search is executed in-process with NumPy over
vectors loaded from PostgreSQL. This is deterministic and adequate for small and
medium corpora; for very large corpora move the cosine search into SQL using
pgvector operators and an ANN index. This is an intentional, documented
trade-off, not a silent one.

Integration test:

```bash
RAGEVAL_TEST_DATABASE_URL='postgresql://user:pass@host:5432/db' uv run pytest tests/test_postgres.py
```

## Observability

- Structured JSON logs by default (`RAG_LOG_JSON=true`) include timestamp,
  level, event, request ID and fields such as document ID, chunk count and
  latency. Credential-like fields are redacted.
- Every `/query` request gets a request ID bound to the logging context.
- `/health` exposes index counts and the active provider configuration.
- Evaluations are versioned JSON reports (`reports/evaluation.json`) so
  regressions are comparable across commits.

## Privacy and data retention

- Default providers (`hashing`, `lexical`, `extractive`) run locally. No document
  text or query leaves the process.
- `openai-compatible` embeddings/LLM and `cohere` reranking send text to third
  parties. Before enabling them with sensitive material, verify the provider's
  Zero Data Retention terms, regional processing, encryption and sub-processors,
  and record the assessment here.
- API keys come only from environment variables; `.env` is gitignored and log
  redaction masks credential-like keys.
- Source URIs and chunk IDs are stored for traceability. Deleting a document via
  `--prune` removes its chunks and embeddings.

## Failure modes

| Symptom | Likely cause | Action |
|---|---|---|
| Startup fails with "different embedding provider/model/dimension" | Index built with another config | Rebuild the index or restore the matching provider config |
| Answer abstains on answerable questions | `min_confidence` too high, or poor retrieval | Inspect `evidence` in the answer JSON; tune retrieval before lowering the threshold |
| Citation points to the wrong chunk | Chunk overlap or reranker quality | Check chunk size/overlap and reranker metrics in the benchmark |
| Ingestion reports `unchanged` for edited files | Content hash identical (only metadata changed) | Expected: versioning is content-based |
| Postgres load fails | Missing pgvector extension or wrong DSN | Apply `deploy/schema.sql` and check connectivity |

## Acceptance evidence

Latest recorded run on the golden corpus (`top_k=10`):

| Metric | Value |
|---|---|
| Recall@10, answerable queries | 1.000 |
| nDCG@10, answerable queries | 0.893 |
| Faithfulness | 0.800 |
| Answer relevance | 0.800 |
| Citation correctness | 0.767 |
| Abstention accuracy | 1.000 |
| Latency p95 (local, ms) | 1.57 |
| Cost per query (local, USD) | 0.000 |

See `reports/evaluation.json` and `reports/benchmark.json` for the full data.
The benchmark showed lexical and hybrid configurations tied on recall and
answer relevance at α ∈ {0.25, 0.5}; the lexical reranker improved abstention
accuracy from 0.933 to 1.000. Defaults keep α=0.5 for robustness across corpora.
