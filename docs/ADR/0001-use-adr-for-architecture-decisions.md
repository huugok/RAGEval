# ADR-0001: Record architectural decisions as ADRs

- Status: Accepted
- Date: 2026-12-01

## Context

RAGEval is a multi-stage system with several replaceable providers. Decisions
about storage, retrieval fusion, provider contracts and privacy are expensive
to reverse and must be understandable by future maintainers.

## Decision

Keep short, numbered ADRs in `docs/ADR/`. Each ADR records context, decision,
consequences and alternatives. An ADR is immutable once accepted; superseding
decisions get a new ADR that references the old one.

## Consequences

- Reviewers can understand *why* a component exists, not only *what* it does.
- Every provider or storage change must check whether an ADR needs updating.
