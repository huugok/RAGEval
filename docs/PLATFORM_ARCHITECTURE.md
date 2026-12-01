# RAGEval as an agent-native evaluation platform

## Purpose

RAGEval is no longer only a RAG chatbot. It is a **machine-first evaluation and
benchmarking service** that external coding agents (Claude Code, Codex, etc.)
use to evaluate, diagnose and optimize *their own* RAG systems. Humans can read
the same artifacts, but no human step is required to run a workflow.

## System context

```
 coding agent ──JSON/HTTP or CLI──> Ival platform
                                      │
              ┌───────────────────────┼───────────────────────┐
              ▼                       ▼                       ▼
        system registry        dataset registry        experiment store
              │                       │                       │
              ▼                       ▼                       ▼
        adapter factory        validation           runs/<id>/result.json
              │                                              │
              ▼                                              ▼
   local RAG / HTTP RAG                          diagnostics + feedback
```

## Core concepts

| Concept | Meaning |
|---|---|
| **System** | A registered RAG system behind a typed adapter (`local` or `http`). |
| **Dataset** | A versioned JSONL file of cases with expected results and intent tags. |
| **Experiment** | One reproducible run: system + dataset + configuration + repetitions. |
| **Result** | Machine-readable metrics, per-case diagnostics, trace and artifacts path. |
| **Comparison** | Diff between two experiments with regressions and improvements. |
| **Finding** | Structured diagnosis: code, severity, evidence, recommended actions. |
| **Feedback** | Prioritized, actionable recommendations produced from findings. |

## Adapter contract

Adapters translate a heterogeneous RAG system into a minimal, stable protocol:

```
retrieve(query, top_k, filters) -> list[RetrievedItem]
generate(query, evidence)       -> GeneratedOutput
health()                        -> HealthStatus
```

`RetrievedItem` carries `chunk_id`, `document_id`, `text`, `score`, `source_uri`
and metadata. `GeneratedOutput` carries `text`, `citations`, `confidence`,
`abstained` and usage/cost fields. Adapters are selected by a `kind` string;
arbitrary code is never imported from configuration. See ADR-0009.

## Agent-facing interfaces

1. **CLI** — every command emits JSON on stdout by default, with stable exit
   codes (`0` success, `2` validation, `3` runtime, `4` not found).
2. **HTTP API** — `/v1/*` endpoints with a `/v1/manifest` capability document
   describing endpoints, schemas and workflow examples.
3. **Artifacts** — each experiment writes `runs/<id>/result.json`,
   `trace.jsonl` and `feedback.json`, so agents can re-read results without
   re-running experiments.

See [AGENT_INTERFACE.md](AGENT_INTERFACE.md) for the exact protocol.

## Diagnostics

Findings are computed from measured metrics, not from an LLM guessing:

- low recall with high MRR → candidate generation problem;
- high recall with low MRR → reranking problem;
- high faithfulness failures → generation prompting or context construction;
- abstention on answerable cases → confidence threshold or evidence coverage;
- citation mismatches → chunk identity/metadata or answer validation;
- latency/cost outliers → provider choice, candidate count or context size.

Each finding includes the exact case IDs and metric values that triggered it,
plus concrete configuration changes. See ADR-0010.

## Privacy

Datasets and retrieved text stay local unless an HTTP adapter is explicitly
configured. HTTP adapters never log document bodies by default; they log
metadata only. Credentials are read from environment variables or a local
registry file excluded from version control.

## Relationship to the RAG implementation

The original RAG pipeline remains in `src/rageval/{ingestion,processing,indexing,
retrieval,reranking,generation}` and is exposed as the `local` adapter. It is
the reference system used by the platform's own regression suite, not the
platform's only possible target.
