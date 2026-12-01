# ADR-0002: Offline-first, pluggable model providers

- Status: Accepted
- Date: 2026-12-01

## Context

There are no provider credentials in the development environment. Corporate
documents may be sensitive, and external APIs imply cost, latency and data
retention obligations (Cohere Parse/Rerank, Gemini embeddings, etc.). The
system must still be a real, working RAG pipeline in development and CI.

## Decision

Define typed provider protocols (`EmbeddingProvider`, `Reranker`, `LLMProvider`).
Default implementations are local and deterministic:

- `HashingEmbeddingProvider`: signed feature hashing over word and character
  n-grams with sublinear term frequency and IDF weighting, L2-normalized.
- `LexicalReranker`: BM25-style re-scoring of query/chunk pairs.
- `ExtractiveLLMProvider`: selects and compresses evidence sentences into a
  grounded answer with explicit citations and abstention.

Real API providers (OpenAI-compatible LLM/embeddings, Cohere Rerank) are
implemented as HTTP adapters selected by configuration, not as stubs. They are
never called unless explicitly configured with a base URL and key.

## Consequences

- Tests and evaluation are reproducible and free; CI needs no network.
- Answer quality with the extractive provider is bounded; production should
  configure a real LLM and embedding model.
- External providers must be reviewed for Zero Data Retention before use with
  sensitive data (tracked in `docs/OPERATIONS.md`).

## Alternatives

- **Require Cohere/Gemini/Neon from day one**: rejected — blocks development
  without keys and makes provider choice an architectural dependency.
- **Mock providers in tests only**: rejected — the default runtime would not
  actually work offline.
