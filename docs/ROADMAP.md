# Roadmap and acceptance criteria

Each phase ends with working software, tests and an atomic commit.

| Phase | Scope | Acceptance criteria |
|---|---|---|
| 0 | Repo, tooling, architecture, ADRs | `uv sync --extra dev` works; docs exist |
| 1 | Domain models + configuration + structured logging | Pydantic validation tests pass; config loads from env |
| 2 | Ingestion + parsing + chunking | Idempotent re-ingest; chunk IDs stable; heading metadata preserved |
| 3 | Indexing: embeddings, BM25, vector, snapshot store | Rebuild deterministic; dimension mismatch rejected; persistence round-trip |
| 4 | Retrieval: lexical, semantic, hybrid, filters, top-K | Hybrid beats or matches lexical/semantic on golden recall@K |
| 5 | Reranking + context selection | Reranker changes ranking; low-evidence candidates filtered |
| 6 | Generation + citations + abstention | Answers cite source chunks; insufficient evidence abstains |
| 7 | Evaluation framework + golden dataset | All required metrics computed; report reproducible |
| 8 | HTTP API + CLI | End-to-end ingest → query → evaluate via API/CLI |
| 9 | Docker + operations docs | Clean-environment install and startup verified |
| 10 | Benchmark-driven tuning | Config alternatives compared; chosen defaults justified by data |

## Measurable targets (initial baselines, to be revised after first benchmark)

- Retrieval Recall@10 ≥ 0.90 on the golden set.
- Citation correctness ≥ 0.95 (cited chunks contain the supporting fact).
- Zero answers with unsupported factual claims in the golden set.
- Abstention on 100% of queries marked as unanswerable.
- p95 end-to-end latency < 500 ms with local providers on the golden set.
- Deterministic results for the same index and configuration (seeded).
