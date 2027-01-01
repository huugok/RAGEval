# Evaluation Methodology

## 1. Chunking-Independent Span Relevance

Different RAG pipelines chunk documents differently, so comparing internal `chunk_id` values breaks whenever you change chunk size, overlap, or parser.

RAGEval instead matches each retrieved chunk against the question's `gold_spans`:
1. Both texts are normalized (`rageval.text.normalize_text`): casefolded, accents stripped, currencies unified (`€`/`euros` → `eur`, `$`/`dollars` → `usd`), thousands separators removed, and common time units normalized.
2. If the retrieved chunk specifies `document_id` or `source_uri`, it must match the gold span's `document_id` (by relative path or stem).
3. Overlap is the length of the longest contiguous match divided by the length of the shorter normalized passage, requiring at least **2 non-stopword content tokens**. A chunk covers a gold span when `overlap >= threshold` (default `0.6`).

## 2. Retrieval & Reranking Metrics

All metrics are computed per answerable case across every cutoff `K` (default `1, 3, 5, 10`):

- **Span Recall@K:** fraction of the case's distinct `gold_spans` covered by at least one chunk in top-K. Unlike naive chunk-ID recall, retrieving 1 of 2 required excerpts accurately scores `0.50`, not `1.00`.
- **Hit Rate@K:** `1.0` if at least one gold span is covered in top-K, else `0.0`.
- **Full Coverage@K:** `1.0` if *every* required gold span for the question is covered in top-K, else `0.0`. Essential for multi-excerpt / multi-document questions.
- **MRR:** `1 / rank` of the first chunk covering any gold span (`0.0` if none).
- **Document-Aware Span nDCG@K:** Each gold span earns `1 / log2(rank + 1)` at the rank of the **first** chunk that covers it (duplicate overlapping chunks earn zero extra gain). The ideal DCG groups spans by `document_id`, because spans in the same document can be co-located in one chunk whereas spans in different documents require distinct ranks. Strictly bounded in `[0.0, 1.0]`.
- **Precision@K:** fraction of top-K slots whose chunk covers at least one gold span.

When `reranked` is present in `results.jsonl`, RAGEval evaluates both stages identically and computes exact paired deltas (`ΔMRR`, `ΔRecall@K`, `ΔHit@K`, `ΔFullCoverage@K`, `ΔnDCG@K`, `ΔPrecision@K`), plus:
- `improved_cases`, `degraded_cases`, `unchanged_cases`
- `promoted_to_top1` (cases where the reranker moved the first gold hit to rank 1)
- `lost_in_rerank_case_ids` (cases where retrieval covered more gold spans at primary K than the reranker kept)

## 3. Paired Bootstrap A/B Comparison (`rageval compare`)

Comparing two averages without variance leads coding agents to chase noise. `rageval compare` computes a deterministic two-sided paired bootstrap test (`1000` resamples, fixed seed) over per-case differences:
- Requires `n >= 6` (exact sign-test fallback on zero-variance diffs) and warns when `n < 20` (`underpowered: true`).
- Declares `improved` or `regressed` only when statistically significant (`p < 0.05` and 95% CI excludes `0`) **and** `|delta| >= min_effect` (default `0.02`); otherwise declares an honest `tie`.

## 4. Delegated Answer Evaluation & Root-Cause Attribution

Answer prose quality is evaluated by the developer's own coding model using a discrete 0–2 rubric (`correctness`, `faithfulness`, `completeness`, `verdict`: `pass|partial|fail`).

When imported via `rageval answers import`, RAGEval cross-references answer verdicts against primary-K `full_coverage_at_k` to separate:
- **Generation failures (`retrieval_ok_but_answer_fail`):** all gold excerpts were retrieved, yet the answer failed → fix prompt/model/abstention.
- **Retrieval failures (`retrieval_miss_and_answer_fail`):** gold excerpts were missing and the answer failed → fix chunking/embeddings/reranking.
