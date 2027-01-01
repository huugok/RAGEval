# Architecture

RAGEval is intentionally flat and minimal: **12 modules, 1 runtime dependency (`pydantic`), zero external LLM calls.**

```text
Documentation Corpus ──► corpus.py (inspect) ──► Developer's Coding Model
                                                         │ drafts golden.jsonl
                                                         ▼
                                                dataset.py (validate / freeze)
                                                         │
Your RAG Pipeline (any stack) ──► results.jsonl ─────────┼──► evaluator.py (retrieval + reranking)
                                                         │         │
                                                         │         ├──► compare.py (paired bootstrap A/B)
                                                         │         │
                                                         └──► answers.py (prepare bundle)
                                                                   │
                                                                   ▼
                                                        Developer's Coding Model
                                                                   │ writes reviews.jsonl
                                                                   ▼
                                                        answers.py (import + root-cause attribution)
```

## Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `models.py` | Pydantic v2 schemas, JSONL loaders/savers, canonical SHA-256 helpers |
| `errors.py` | Typed error hierarchy mapped to deterministic exit codes |
| `text.py` | Accent/currency/number/unit normalization |
| `corpus.py` | Safe corpus loading (symlink-escape guard) and heading-aware passage extraction |
| `relevance.py` | Chunking-independent span overlap and automatic offset resolution |
| `dataset.py` | Dataset validation, anti-copying/duplicate checks, coverage, immutable freeze |
| `metrics.py` | Pure retrieval/reranking metrics (`Span Recall@K`, `Hit@K`, `Full Coverage@K`, `MRR`, doc-aware `nDCG@K`, `Precision@K`) |
| `evaluator.py` | Stage evaluation, pre/post-rerank deltas, diagnostics, Markdown rendering |
| `stats.py` | Pure-stdlib deterministic bootstrap CI and paired bootstrap test |
| `compare.py` | Paired statistical A/B comparison across evaluation reports |
| `answers.py` | Review bundle creation (`json`/`md`) and review import with retrieval-vs-generation attribution |
| `cli.py` | Single `rageval` JSON-first CLI |
