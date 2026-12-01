# ADR-0005: Grounded answers with citations and abstention

- Status: Accepted
- Date: 2026-12-01

## Context

Plausible-but-wrong answers are the main failure mode of RAG. Users must be
able to verify each claim against the original source, and the system must
refuse to answer when evidence is insufficient or contradictory.

## Decision

- Generation receives only retrieved, reranked chunks with stable IDs.
- Every sentence of the answer carries at least one citation to a chunk ID and
  source URI. Uncited claims are rejected by validation before returning.
- A confidence score combines reranker score, evidence coverage and agreement
  between independent chunks. Below `min_confidence`, the system abstains and
  returns the best evidence snippets instead of an answer.
- Conflicting evidence (similar scores supporting opposite claims) triggers a
  "conflicting evidence" abstention.

## Consequences

- Answer quality is auditable with citation-correctness and faithfulness
  metrics in the evaluation framework.
- Abstention reduces answer coverage on borderline queries; this is an
  explicit, measurable trade-off.
- The extractive baseline can only cite text it retrieved; real LLMs must be
  instructed and validated the same way.
