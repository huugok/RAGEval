# CLI Reference

RAGEval ships two CLI entrypoints:

- **`ival`** — Machine-first platform CLI. All commands emit JSON to `stdout` and errors to `stderr`, **except `ival tui`**, which launches an interactive `curses` UI or prints a formatted text table (`--print`).
- **`rageval`** — Direct CLI for the RAG Core pipeline.

---

## `ival` Commands

### Discovery
- `ival manifest` — Print machine-readable capabilities, `/v1` endpoints, and exit codes.

### Projects
- `ival projects init <id> --corpus <path> [--name <str>] [--language <code>] [--domain <str>] [--seed <int>] [--budget-usd <float>]`
- `ival projects list`

### Systems
- `ival systems register --id <id> --name <str> --kind {local,http} [--description <str>] [--config-json <json>] [--capability model_override ...]`
- `ival systems list`
- `ival systems health <system_id>`

### Datasets & Corpus
- `ival datasets register <path> --id <id> [--name <str>] [--version <str>] [--description <str>] [--corpus <path>]`
- `ival datasets list`
- `ival datasets migrate --input <v1.jsonl> --output <v2.jsonl>`
- `ival datasets synthesize <project_id> [--n <int>] [--seed <int>] [--dry-run] [--max-cost-usd <float>] [--generator <profile>] [--generator-json <json>]`
- `ival datasets validate <project_id>`
- `ival datasets review <project_id> [--decisions-json <json_or_path>]`
- `ival datasets freeze <project_id> [--split 60/40] [--seed <int>]`
- `ival datasets coverage <project_id>`
- `ival datasets import-logs <project_id> <logs.jsonl>`
- `ival corpus ingest <project_id>`

### Model Profiles
- `ival models register --from-file <yaml_or_json> [--project <id>] [--overwrite] [--allow-missing-env]`
- `ival models register --id <id> --role {embedding,reranker,llm,judge} [--preset <name>] [--extends <id>] [--provider <str>] [--model <str>] [--base-url <url>] [--api-key-env <ENV>] [--family <str>] [--dimensions <int>] [--effort <str>] [--temperature <float>] [--max-tokens <int>] [--retries <int>] [--input-price-per-1k <float>] [--output-price-per-1k <float>] [--parameters-json <json>] [--spec-json <json>] [--description <str>] [--project <id>] [--overwrite] [--allow-missing-env]`
- `ival models list [--role {embedding,reranker,llm,judge}] [--project <id>]`
- `ival models get <profile_id> [--project <id>]`

### Experiments & Diagnostics
- `ival experiments run --system <id> --dataset <id> [--top-k <int>] [--gold-overlap <float>] [--comparison-mode {end_to_end,fixed_retrieval,gold_context}] [--retrieval-system <id>] [--mode {lexical,semantic,hybrid}] [--reranker {none,lexical,cohere,cross_encoder,http}] [--alpha <float>] [--repetitions <int>] [--models-json <json>] [--project <id>] [--dry-run]`
- `ival experiments list`
- `ival experiments get <experiment_id>`
- `ival feedback <experiment_id>`
- `ival diagnose <experiment_id>`

### Comparison, Scoring & Sweeps
- `ival compare <baseline_id> <candidate_id>`
- `ival scorecard <experiment_id> [--rubric <path>] [--project <id>]`
- `ival leaderboard [--experiments <id> ...] [--rubric <path>] [--project <id>]`
- `ival decide --experiments <id> [<id> ...] [--rubric <path>] [--project <id>]`
- `ival sweep --matrix <yaml_or_json> [--project <id>] [--split {dev,test}] [--dry-run] [--max-cost-usd <float>] [--run-judge]`

### LLM Judge
- `ival judge run <experiment_id> [--project <id>]`
- `ival judge get <experiment_id>`
- `ival judge calibrate <experiment_id> --project <id> --labels <jsonl>`

### Terminal UI
- `ival tui [--view {overview,experiments,leaderboard,models,systems,projects,detail,compare}] [--project <id>] [--experiment <id>] [--baseline <id>] [--candidate <id>] [--print]`

---

## `rageval` Commands (RAG Core)

- `rageval ingest <source_dir> [--prune]` — Ingest and index documents into the configured store.
- `rageval query <question> [--json] [--mode {lexical,semantic,hybrid}] [--top-k <int>]` — Run a single query and return grounded answer + citations.
- `rageval evaluate [--dataset <path>] [--corpus <dir>] [--top-k <int>] [--output <path>]` — Run legacy evaluation against a dataset.
- `rageval benchmark [--dataset <path>] [--corpus <dir>] [--top-k <int>] [--output <path>]` — Compare retrieval/reranker presets.
- `rageval serve [--host 127.0.0.1] [--port 8000]` — Start the FastAPI HTTP server.
