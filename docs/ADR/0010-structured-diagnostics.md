# ADR-0010: Structured, evidence-backed diagnostics

- Status: Accepted
- Date: 2026-12-01

## Context

An agent optimizing a RAG system needs to know *what* is wrong and *what to
change*, not just a metric summary. Free-text advice is hard to act on and
cannot be regression-tested.

## Decision

Produce `Finding` objects with a stable `code`, `severity`, `title`, affected
case IDs, measured values and a list of `recommended_actions`. Actions reference
concrete configuration keys and include the expected direction of impact.
Findings are derived from deterministic rules over experiment results. An LLM
may summarize them, but it is not the source of truth.

## Consequences

- Feedback is reproducible and diffable across runs.
- Agents can map a finding code to a specific optimization step.
- Rule coverage must be tested with synthetic results.

## Alternatives

- **LLM-generated qualitative review**: rejected — non-deterministic and
  untraceable.
- **Only aggregate metrics**: rejected — not actionable.
