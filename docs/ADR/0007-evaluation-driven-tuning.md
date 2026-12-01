# ADR-0007: Choose defaults from benchmark results

- Status: Accepted
- Date: 2026-12-01

## Context

Retrieval defaults (mode, RRF weight, reranker) are easy to guess and hard to
validate by inspection. The golden dataset makes them measurable.

## Decision

`rageval benchmark` evaluates a grid of modes (lexical, semantic, hybrid),
hybrid weights (0.25, 0.5, 0.75) and rerankers (none, lexical) on the same
versioned dataset, producing `reports/benchmark.json`. Defaults are chosen from
those numbers and recorded in `docs/OPERATIONS.md`. Retrieval metrics are also
reported separately for answerable queries, because unanswerable queries have
no relevant chunks by design and would otherwise deflate Recall@K.

## Measured outcome (golden v1, top_k=5)

- Lexical, hybrid α=0.25 and hybrid α=0.5 tie at Recall@5 = 0.800 and answer
  relevance = 0.800. Semantic alone reaches Recall@5 = 0.767.
- The lexical reranker raises abstention accuracy from 0.933 to 1.000.
- α=0.75 lowers answer relevance to 0.733 in one configuration.

## Consequences

- Default: hybrid with α=0.5 and the lexical reranker. It matches the best
  observed quality and is less dependent on one retrieval channel.
- Any future default change must include a new benchmark report.
- The dataset is small and domain-specific; these numbers are baselines, not
  universal claims. Expand the corpus before production rollout.
