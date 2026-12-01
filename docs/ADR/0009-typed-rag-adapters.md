# ADR-0009: Typed adapters for external RAG systems

- Status: Accepted
- Date: 2026-12-01

## Context

External RAG systems differ in API shape, authentication and output format.
Configuration must not become arbitrary code execution, and evaluations must be
comparable across systems.

## Decision

Define one adapter protocol (`retrieve`, `generate`, `health`) returning typed
`RetrievedItem` / `GeneratedOutput` objects. Two kinds are supported:

- `local`: the in-process RAGEval pipeline (reference implementation).
- `http`: a configurable HTTP adapter with endpoints for retrieval and
  generation, bearer-token authentication from an environment variable,
  timeouts and retries.

Registry entries store only adapter kind and connection parameters. No module
path or executable code is accepted from configuration.

## Consequences

- Any system with an HTTP API can be evaluated without modifying Ival.
- Comparisons are fair because metrics operate on the same normalized types.
- Adding a new protocol requires a new adapter kind in code, with tests.

## Alternatives

- **Dynamic plugin imports from config**: rejected — remote code execution risk.
- **Screen scraping / log parsing**: rejected — unstable and not comparable.
