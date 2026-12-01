# ADR-0011: Immutable experiment artifacts

- Status: Accepted
- Date: 2026-12-01

## Context

Agents compare configurations iteratively and need to reproduce or audit past
results. Returning only an in-memory response loses evidence and prevents
comparison across sessions.

## Decision

Each experiment is assigned a deterministic ID from a hash of its configuration
and dataset version. It writes `runs/<id>/result.json`, `trace.jsonl` and
`feedback.json`. Results include the full config snapshot, adapter/dataset
versions and per-case evidence. Re-running the same experiment overwrites the
same artifact path with identical content (except timestamps).

## Consequences

- An agent can fetch a previous result by ID and compare experiments offline.
- Artifacts are easy to commit, share and diff.
- Stored datasets must therefore be versioned and immutable once registered.
