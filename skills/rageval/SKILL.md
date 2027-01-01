---
name: rageval
description: "Build a golden evaluation dataset from a RAG project's documentation, measure chunking-independent retrieval and reranking metrics (Recall@K, Hit@K, Full Coverage@K, MRR, nDCG@K, Precision@K, pre/post-rerank deltas, paired bootstrap A/B tests), and evaluate generated answers directly using your own coding model. Use when evaluating, benchmarking, or improving a RAG pipeline."
---

# RAGEval — Agent Workflow

RAGEval never calls external LLM APIs. **You (the developer's coding model)** author the golden dataset from the project's docs and judge the written answers; RAGEval handles deterministic validation, chunking-independent span matching, retrieval/reranking metrics, and paired bootstrap significance tests.

## Decision Procedure

Start every RAG evaluation request by checking what already exists:

```text
Does the project have a frozen golden dataset?
├── No  → Run Phase 1 (Author & Freeze Golden Dataset)
└── Yes → Does a results JSONL exist for the current RAG version?
          ├── No  → Run Phase 2 (Capture RAG Run Output)
          └── Yes → Run Phase 3 (Measure Retrieval & Reranking)
                    ├── Improving RAG? → Apply one change, re-run Phase 2–3, run `rageval compare`
                    └── Evaluating answer quality? → Run Phase 4 (Review & Import Answers)
```

---

## Phase 1: Author & Freeze the Golden Dataset

1. **Inspect the entire corpus first:**
   ```bash
   rageval corpus inspect <corpus_dir> --max-passages 200
   ```
   Never draft questions from memory or from only the first document — every document in `documents[]` must be covered unless the user explicitly scopes the test.

2. **Draft `golden.jsonl` (one `GoldenCase` JSON object per line):**
   - **Target mix:**
     - ~40% single-excerpt `factual` / `numeric` / `procedure` questions.
     - ~40% multi-excerpt `multi_hop` / `comparison` questions requiring 2+ `gold_spans` (from different sections or documents). Single-span questions alone hide multi-part recall failures.
     - ~15–20% `unanswerable` questions (`"answerable": false`, `"gold_spans": []`) on plausible topics absent from the corpus, so you can catch hallucinations during answer review.
   - **Always paste verbatim `text` from the document in `gold_spans`** (with `document_id`). Do **not** guess character `start`/`end` offsets by hand — let `--resolve-offsets` compute exact offsets so they never drift.
   - **Never copy the passage phrasing into `query`.** Rephrase using realistic user vocabulary (synonyms, indirect questions). Copying the passage makes BM25 artificially score 1.0 and hides real retrieval failures.
   - **Include `key_points`** (short checklist of facts/numbers/steps) on answerable cases so answer evaluation in Phase 4 stays consistent across runs.

   Example line:
   ```json
   {"id":"q01","query":"¿Hasta cuánto indemniza el seguro si hay una fuga de agua?","type":"numeric","difficulty":"easy","language":"es","answerable":true,"gold_spans":[{"document_id":"policy","text":"La póliza cubre daños por agua hasta 1000 EUR."}],"key_points":["1000 EUR por daños por agua"]}
   ```

3. **Validate, resolve offsets, and fix every error:**
   ```bash
   rageval dataset validate golden.jsonl --corpus <corpus_dir> --resolve-offsets --output golden.resolved.jsonl --strict
   ```
   - Fix all `errors` (`missing_document`, `excerpt_not_found`, `invalid_offsets`).
   - Address `query_copies_passage`, `near_duplicate_query`, and `uncovered_documents` warnings before freezing.

4. **Freeze the dataset before running any experiments:**
   ```bash
   rageval dataset freeze golden.resolved.jsonl --corpus <corpus_dir> --output datasets/v1 --split 60/40 --seed 7
   ```
   Omit `--split` when the corpus is small (<25 cases) to emit a single `datasets/v1/golden.jsonl`. **Never edit a frozen dataset** — changing test cases mid-iteration invalidates before/after comparisons. Create `datasets/v2` if requirements change.

---

## Phase 2: Capture RAG Run Output (`results.jsonl`)

Write a minimal, throwaway script inside the user's project (in whatever language/stack the RAG uses) that iterates over the frozen dataset and writes one `RunEntry` JSON object per line:

```json
{
  "case_id": "q01",
  "retrieved": [
    {"text": "...", "document_id": "policy", "chunk_id": "c1", "score": 0.82}
  ],
  "reranked": [
    {"text": "...", "document_id": "policy", "chunk_id": "c1", "score": 0.96}
  ],
  "answer": "La póliza cubre daños por agua hasta 1.000 €.",
  "retrieval_ms": 14.2,
  "rerank_ms": 38.5
}
```

- **Always emit both `retrieved` (pre-rerank) and `reranked` (post-rerank)** whenever the RAG has a reranker. Without both lists, RAGEval cannot detect `reranker_regression` or `lost_in_rerank` cases.
- **Always include the full chunk `text`.** RAGEval matches by normalized span overlap, not chunk IDs, so truncated text causes false misses.
- Include `document_id` (or `source_uri`) when available so identically worded snippets from unrelated documents do not false-match.

---

## Phase 3: Measure Retrieval & Reranking, Diagnose, Iterate

1. **Run evaluation:**
   ```bash
   rageval evaluate --dataset datasets/v1/golden.jsonl --run runs/baseline.jsonl --k 1,3,5,10 --output reports/baseline.json --md reports/baseline.md
   ```

2. **Act strictly on the deterministic diagnostics** (do not guess which layer to tune):
   - `low_recall` → Fix **retrieval**, not the prompt. Check chunk size/overlap, heading preservation, embedding model, or add BM25+vector hybrid search.
   - `incomplete_multi_span` → Fix **multi-part recall**. Raise retrieval candidate depth, diversify results across documents, or decompose compound queries.
   - `poor_ranking` (high recall, low MRR) → Fix **ranking**. Add/tune a reranker or rebalance hybrid weights; do not re-chunk first.
   - `reranker_regression` or non-empty `lost_in_rerank_case_ids` → Inspect those exact `case_ids`. Widen the pre-rerank pool, check reranker language support, or relax score cutoffs.
   - `low_precision` → Tighten top-K or reranker score threshold sent to the LLM.

3. **Verify every change with a paired bootstrap comparison:**
   ```bash
   rageval compare reports/baseline.json reports/candidate.json --min-effect 0.02
   ```
   - Never claim an improvement when `overall_verdict` is `"tie"` — small noisy deltas on <20 cases are not real gains. Inspect `top_improved_case_ids` and `top_regressed_case_ids` before keeping a change.

---

## Phase 4: Evaluate Written Answers Yourself & Import Scores

RAGEval intentionally leaves answer prose judgment to you.

1. **Generate the compact review packet:**
   ```bash
   rageval answers prepare --dataset datasets/v1/golden.jsonl --run runs/candidate.jsonl --format md --output reports/review_bundle.md
   ```

2. **Read `reports/review_bundle.md` and score every answer** against its `Gold Excerpts`, `Key points`, and `Context sent to LLM` using the 0–2 rubric:
   - `correctness` (0–2): factual accuracy against `Gold Excerpts` (for `UNANSWERABLE`, score `2` only if the RAG cleanly abstains; `0` if it invents an answer).
   - `faithfulness` (0–2): every claim grounded in `Context sent to LLM` (no hallucinations, even if factually true from world knowledge).
   - `completeness` (0–2): covers all `Gold Excerpts` and `Key points`.
   - `verdict`: `"pass"` (`correctness == 2` and `faithfulness == 2` and `completeness >= 1`), `"partial"`, or `"fail"`.

3. **Write `reviews.jsonl` (one `AnswerReview` per line) and import it:**
   ```json
   {"case_id":"q01","correctness":2,"faithfulness":2,"completeness":2,"verdict":"pass","rationale":"Accurately states 1000 EUR from cited policy chunk."}
   ```
   ```bash
   rageval answers import --report reports/candidate.json --reviews reports/reviews.jsonl --output reports/candidate.json --md reports/candidate.md
   ```

4. **Use root-cause attribution in `answer_summary` to decide next steps:**
   - `retrieval_miss_and_answer_fail` (`retrieval_failure_case_ids`) → Go back to Phase 3; prompting cannot fix missing evidence.
   - `retrieval_ok_but_answer_fail` (`generation_failure_case_ids`) → All gold excerpts were in top-K, yet generation failed. Fix the system prompt, context formatting, abstention rules, or generator model.
