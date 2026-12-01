# ADR-0003: Hybrid retrieval with Reciprocal Rank Fusion

- Status: Accepted
- Date: 2026-12-01

## Context

Lexical BM25 handles exact terms, identifiers and acronyms; vector search
handles paraphrases. Their score scales are incomparable, so score averaging
is unstable across providers and corpora.

## Decision

Run BM25 and vector search independently over a candidate pool, then fuse the
**rankings** with Reciprocal Rank Fusion:

```
RRF(d) = Σ_strategy  alpha_s / (rrf_k + rank_s(d))
```

`alpha_hybrid` weights semantic vs lexical contribution; `rrf_k` dampens the
top ranks. Filters apply before both searches. A separate reranker re-scores
the fused candidates.

## Consequences

- No score normalization is required; providers can be swapped without
  recalibrating weights.
- Rank-only fusion discards absolute confidence; the reranker and final
  confidence estimator restore a calibrated signal.
- Tunable via configuration and measurable with Recall@K / nDCG@K benchmarks.
