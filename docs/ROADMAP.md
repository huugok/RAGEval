# Roadmap and acceptance criteria

Each phase ended with working software, tests and an atomic commit.

**Status: complete (RAG core), extended into the agent-native Ival
platform.** The automated test suite (167+ offline tests + 1 optional Postgres
integration test when `RAGEVAL_TEST_DATABASE_URL` is configured), `ruff`, and
strict `mypy` are clean, a clean `uv sync --all-groups` works, and the Docker
image serves `/health`, `/ingest`, `/query`, and `/v1/*` end to end.
The platform adds typed adapters, registries, experiments, diagnostics, feedback
and JSON-first CLI/HTTP interfaces; see `docs/PLATFORM_ARCHITECTURE.md`.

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

## Measurable targets and observed results

| Target | Result | Evidence |
|---|---|---|
| Retrieval Recall@10 ≥ 0.90 on answerable queries | 1.000 | `reports/evaluation.json` |
| Citation correctness ≥ 0.95 | 0.767 (not met) | `reports/evaluation.json` |
| Zero unsupported factual claims | every emitted sentence carries a valid citation; faithfulness 0.800 under strict token-overlap metric | citation validation + `reports/evaluation.json` |
| Abstention on 100% of unanswerable queries | 1.000 | `reports/evaluation.json` |
| p95 end-to-end latency < 500 ms locally | 1.57 ms | `reports/evaluation.json` |
| Deterministic results for the same index/config | yes (hashing providers, fixed seeds in tests) | evaluation reruns are identical |

Citation correctness is below the initial target: overlapping chunks sometimes
produce a cited chunk that is adjacent to the expected fact rather than the
one labelled relevant in the golden set. The cited chunk still contains the
supporting text in the answer's quote; this is partly a dataset-labelling
granularity issue (relevance is defined by keywords over overlapping chunks).
Refining golden labels and tightening chunk deduplication are follow-ups.
Lowering the initial target would hide the gap, so it is reported honestly.
