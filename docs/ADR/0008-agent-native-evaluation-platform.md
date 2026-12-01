# ADR-0008: Agent-native evaluation platform

- Status: Accepted
- Date: 2026-12-01

## Context

The consumers of RAGEval are autonomous coding agents building RAG systems.
They need to register a system, run experiments, compare configurations and get
actionable feedback without human interaction or UI navigation.

## Decision

Make structured JSON the primary interface, in both CLI and HTTP forms. Every
operation returns a typed object with a stable schema and machine-readable error
codes. Experiments persist artifacts under `runs/<id>/` so results can be
fetched later by ID. A `/v1/manifest` endpoint advertises capabilities and
workflow examples to agents.

## Consequences

- Agents can drive the whole loop programmatically; no HTML UI is required.
- Schemas are part of the public contract and must be versioned.
- Human-readable summary output is optional and secondary.

## Alternatives

- **Dashboard-first tool**: rejected — unusable by autonomous agents.
- **Library-only**: rejected — agents need a stable, language-neutral boundary.
