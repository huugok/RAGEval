# Offline Quickstart

This example walks through the full RAGEval workflow using the sample corpus in
`datasets/golden/documents/` and two simulated RAG runs (`baseline_run.jsonl` and
`candidate_run.jsonl`) with zero API keys.

## Run it

```bash
bash examples/quickstart/run_quickstart.sh
```

To inspect every generated artifact after the script finishes:

```bash
RAGEVAL_DEMO_DIR=./.rageval-demo bash examples/quickstart/run_quickstart.sh
```

## What it demonstrates

1. `rageval corpus inspect` — exposes docs and passages for your coding agent.
2. `rageval dataset validate --resolve-offsets --strict` — verifies every golden excerpt exists in the corpus and resolves exact character offsets.
3. `rageval dataset freeze` — locks an immutable golden dataset with SHA-256 manifest.
4. `rageval evaluate` — measures chunking-independent Retrieval & Reranking metrics (`Recall@K`, `Hit@K`, `Full Coverage@K`, `MRR`, `nDCG@K`, `Precision@K`) plus pre- vs post-rerank deltas and diagnostics.
5. `rageval compare` — paired bootstrap A/B comparison between baseline and candidate runs.
6. `rageval answers prepare` & `rageval answers import` — packages answers for your coding model to review and merges those scores back with retrieval-vs-generation root-cause attribution.
