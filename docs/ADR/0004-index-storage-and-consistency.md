# ADR-0004: Versioned snapshot storage with a PostgreSQL evolution path

- Status: Accepted
- Date: 2026-12-01

## Context

The index contains documents, chunks, BM25 statistics and vectors. These must
stay consistent: mixing vectors from one embedding model with chunks from
another produces silently wrong results. Local development must work without
a database server; production needs durability and concurrent access.

## Decision

Implement a `IndexStore` contract with a `JsonIndexStore` using a single
versioned snapshot file (atomic write via temp file + rename). The snapshot
embeds a manifest: provider name, model, dimension, document content hashes and
schema version. On open, the store validates the manifest against the active
configuration and refuses to serve mismatched indexes.

`PostgresIndexStore` implements the same contract using `pgvector`; the SQL
schema lives in `deploy/schema.sql` and is created on first load. Both backends
share the same domain models and pipeline code. Documents and chunks are written
transactionally; embeddings and the manifest are persisted by `save()`.

## Consequences

- Development and CI are dependency-free and deterministic.
- Snapshot writes replace the whole index: simple and consistent, O(n) per
  write. Acceptable for development corpora; replace with incremental SQL
  upserts in the Postgres backend.
- Configuration drift fails loudly instead of degrading answer quality.
