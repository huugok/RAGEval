# Local Quickstart (Zero API Keys)

This example runs a complete end-to-end RAG evaluation and parameter sweep using only local, deterministic components:

- **Embeddings:** signed feature hashing (`HashingEmbeddingProvider`)
- **Retrieval:** BM25 lexical + dense vector + RRF hybrid
- **Reranking:** deterministic `LexicalReranker`
- **Generation:** extractive grounded generator with citation verification

## Run

From the repository root:

```bash
bash examples/local_quickstart/run_quickstart.sh
```

Or keep the generated workspace to inspect artifacts afterwards:

```bash
RAGEVAL_HOME=./.rageval-demo bash examples/local_quickstart/run_quickstart.sh
```

## What it does

1. Initializes an isolated project `demo` using `datasets/golden/documents`.
2. Synthesizes 8 deterministic candidate cases from the corpus passages.
3. Validates gold spans, applies review decisions, and freezes `dev`/`test` splits (`60/40`).
4. Registers the built-in `local` reference RAG adapter (`storage_backend=memory`).
5. Runs a 3-configuration sweep (`candidates.yaml`) comparing lexical, lexical+rerank, and hybrid+rerank.
6. Displays the JSON leaderboard and formatted overview snapshot.

## Inspecting results

When using `RAGEVAL_HOME=./.rageval-demo`:

- `uv run ival experiments list` — list recorded experiments.
- `uv run ival feedback <experiment_id>` — inspect structured diagnostics and recommendations.
- `uv run ival compare <baseline_id> <candidate_id>` — paired bootstrap comparison (wins/losses/ties).
- Artifacts are stored under `.rageval-demo/runs/<experiment_id>/` (`result.json`, `trace.jsonl`, `feedback.json`).
