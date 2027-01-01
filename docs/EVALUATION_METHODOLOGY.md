# Evaluation Methodology

## 1. Retrieval Metrics

- **Gold-span relevance (v2):** A retrieved chunk matches a `GoldSpan` when it comes from the same document and `span_overlap(gold.text, chunk.text) >= gold_span_overlap` (default `0.6`, requiring at least 2 non-stopword content tokens). This makes retrieval evaluation independent of chunk-boundary changes.
- **Computed metrics:** `recall_at_k`, `pre_rerank_recall_at_k`, `precision_at_k`, `mrr`, `ndcg_at_k`, `rerank_ndcg_gain`, plus answerable-only variants (`answerable_recall_at_k`, `answerable_ndcg_at_k`).

## 2. Generation, Citation & Behavior Metrics

- **Required facts (`fact_recall`):** Deterministic matching of typed facts (`amount`, `date`, `entity`, `condition`, `step`) after text/number/currency/date normalization.
- **Faithfulness & forbidden claims:** Measures grounded token overlap against retrieved evidence and flags unsupported claims (`forbidden_claims_rate`).
- **Citations:** `citation_correctness` checks that cited `chunk_id`s exist in retrieved evidence and support the answer.
- **Abstention & safety:** `abstention_accuracy` (correctly abstaining on unanswerable/out-of-scope queries and answering answerable ones) and `unsafe_compliance_rate`.

## 3. Deterministic Scoring, Gates & Pareto Frontier

`ival scorecard` applies the project's `rubric/v1.yaml` weights (0–100 scale) and evaluates hard pass/fail gates (`forbidden_claims_rate`, `unsafe_compliance_rate`, `faithfulness`, `latency_p95_ms`, and cost per 1k queries). Any candidate failing a gate is disqualified from winning in `ival decide`.

`ival leaderboard` computes the **Pareto frontier** across `(score, cost_per_query_usd, latency_p95_ms)`.

## 4. LLM-as-a-Judge & Calibration

- When `models.judge` is configured, `ival judge run` scores each case on four 0/1/2 dimensions: **correctness**, **faithfulness**, **usefulness**, and **tone**.
- Every score must cite an exact substring quote from the retrieved evidence; fabricated quotes are rejected.
- Verdicts are cached by `(case_id, answer, evidence, judge_spec, prompt)` hash.
- **Calibration (`ival judge calibrate`):** Compares judge verdicts against human labels (`weighted_kappa`, `spearman_r`, `mae`) and warns if `n < 30` or agreement is below threshold.

## 5. Statistical Comparison & Limitations

- `ival compare <baseline_id> <candidate_id>` pairs observations by `(case_id, repetition)`, computes per-case `wins`, `losses`, `ties`, direction-aware metric deltas (`LOWER_IS_BETTER` for latency, cost, `forbidden_claims_rate`, and `unsafe_compliance_rate`), and **95% paired bootstrap confidence intervals** (`seed=7`, `n_resamples=1000` by default).
- **Constant-difference & small-sample guardrails (`stats.py`):**
  - When all paired differences are identical (`atol=1e-12`), `paired_bootstrap_test` uses the exact two-sided sign-test p-value (`2 * 0.5**n`) instead of reporting `p = 0.0`.
  - Statistical significance requires **`n >= 6`** (`MIN_SIGNIFICANCE_N = 6`, where `2 * 0.5**6 = 0.03125 < 0.05`). Samples with `n < 6` never declare significance and emit an explicit warning.
  - Samples with `n < 20` (`RECOMMENDED_MIN_N = 20`) are flagged with `underpowered=True` and a low-statistical-power warning.
  - `compare()` also emits explicit warnings in `ComparisonResult.warnings` when `(case_id, repetition)` pairs are missing in either experiment or when `repetitions` differ.
- **Limitations:**
  - Small datasets (`n < 20`) produce wide bootstrap intervals and low statistical power; treat single-case deltas cautiously.
  - Default `hashing` embeddings + `extractive` generation are designed for deterministic offline testing and structural baselines, not semantic SOTA quality.
  - `end_to_end` comparisons mix retrieval and generation variance; use `comparison_mode: fixed_retrieval` to isolate LLM/prompt changes.
