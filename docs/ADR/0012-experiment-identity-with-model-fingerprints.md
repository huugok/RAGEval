# ADR-0012: Model-aware experiment identity and artifact reuse

- Status: Accepted
- Date: 2026-12-01
- Supersedes the identity rule in ADR-0011

## Context

`ExperimentConfig` originally hashed only retrieval knobs. Two experiments that
differed solely in the LLM or embedding model produced the same ID, so the
second run overwrote the first and model comparisons were impossible.

## Decision

The experiment ID hashes model specs (provider, model, base URL, parameters and
price metadata), dataset content checksum, rubric hash, judge hash, prompt hash
and code revision, in addition to retrieval settings. Identical configurations
reuse the stored artifact instead of rewriting it; a colliding ID with a
different configuration is rejected loudly.

## Consequences

- Comparing models is now reproducible and non-destructive.
- The local adapter derives a separate index name from the embedding fingerprint,
  so changing embeddings cannot silently mix vectors.
- Report timestamps are informational; the ID and stored config are the contract.

## Follow-ups

- `run_n` for intentional repetitions of the same configuration (decision 1 of
  `PLAN_MEJORA.md`) is deliberately deferred; caching is the current behaviour.
