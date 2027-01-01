# Roadmap

This roadmap tracks prioritized improvements for RAGEval following the 20/80 rule: small, low-risk changes with high day-to-day evaluation impact come first, followed by broader optional extensions.

Every item keeps RAGEval's core constraints intact: zero external LLM API calls, offline determinism, stack-agnostic JSONL contracts, and `pydantic` as the only runtime dependency.

---

## Tier 1: High-impact 20/80 improvements

Small, focused changes planned for the next minor release.

### 1. Configurable `--primary-k` in `evaluate` and `compare`

- **Modules:** `src/rageval/evaluator.py`, `src/rageval/compare.py`, `src/rageval/cli.py`
- **Problem:** `_primary_k` currently hardcodes `K=5` whenever `5` appears in `--k`. Production RAG pipelines often pass top-8 or top-12 chunks to the LLM, so diagnostics, `lost_in_rerank`, `compare` verdicts, and answer root-cause attribution can evaluate the wrong cutoff.
- **Plan:** Add `--primary-k <N>` (defaulting to the current heuristic when omitted) so every downstream diagnostic, rerank regression check, comparison headline, and retrieval-vs-generation split aligns with the actual context window sent to generation.

### 2. Fix short-chunk false positives in `span_overlap`

- **Modules:** `src/rageval/relevance.py`
- **Problem:** `span_overlap` divides the longest contiguous match by `min(len(expected), len(actual))`. A tiny retrieved chunk containing only two words from a longer gold span (such as a heading or fragment) can score `1.0` even when the required fact is missing.
- **Plan:** Measure coverage against `len(expected)` (the gold span itself), or expose an explicit matching mode, so short noisy chunks cannot score as full hits while keeping evaluation independent of chunking boundaries.

### 3. Aggregate `generation_ms` and optional cost/token fields

- **Modules:** `src/rageval/models.py`, `src/rageval/evaluator.py`, `src/rageval/compare.py`
- **Problem:** `RunEntry` already accepts `generation_ms`, but `evaluator.py` only aggregates p50/p95 for `retrieval_ms` and `rerank_ms`. Teams also lack an optional place to record per-case token or USD cost figures.
- **Plan:** Aggregate p50/p95 generation latency in `EvaluationReport` and add optional cost/token fields (`retrieval_cost_usd`, `rerank_cost_usd`, `generation_cost_usd`, or total `cost_usd`) so quality, latency, and cost can be weighed together in one report and A/B diff.

### 4. Include answer reviews in `compare` verdicts and count `partial` in `AnswerSummary`

- **Modules:** `src/rageval/compare.py`, `src/rageval/answers.py`
- **Problem:** `compare_reports` computes `answer_diffs` when both reports contain imported reviews, but `overall_verdict` only inspects retrieval/reranking metrics. When iterating on a prompt or generator model with identical retrieval, `overall_verdict` always returns `"tie"`. In addition, `AnswerSummary` excludes `"partial"` verdicts from the retrieval-vs-generation root-cause breakdown.
- **Plan:** Add `--focus retrieval|answers|all` to `rageval compare` (with automatic fallback to answer metrics when retrieval is identical) and include `partial` counts in root-cause attribution.

### 5. Expand multilingual stopwords and normalization

- **Modules:** `src/rageval/relevance.py`, `src/rageval/text.py`
- **Problem:** `_OVERLAP_STOPWORDS` currently covers only Spanish and English, allowing common articles and prepositions in other languages to count as content tokens during span matching.
- **Plan:** Extend the stopword set (starting with Catalan, French, and German, plus extensible language tables) and refine unit/number normalization for multilingual corpora.

---

## Tier 2: Optional medium-term extensions

Larger additions under consideration once Tier 1 lands.

### 1. Validate and freeze against a JSONL corpus manifest

- **Modules:** `src/rageval/corpus.py`, `src/rageval/dataset.py`
- **Goal:** Accept a JSONL document manifest (`{"document_id": "...", "content": "..."}`) exported from databases or external PDF/HTML extractors as an alternative to a directory of `.md`/`.txt` files, keeping RAGEval free of heavy parsing dependencies.

### 2. Table-tolerant and non-contiguous span matching

- **Modules:** `src/rageval/relevance.py`
- **Goal:** `SequenceMatcher.find_longest_match` can drop matches when Markdown tables are split across chunks or reordered during parsing. Add an optional token/n-gram coverage matcher tailored to technical tables and numeric facts.

### 3. Blind pairwise answer review

- **Modules:** `src/rageval/answers.py`, `src/rageval/cli.py`
- **Goal:** Add an `answers compare-prepare` command that pairs answers from two runs anonymously (`Model A` vs `Model B`) with seeded random ordering, reducing position and familiarity bias when a coding model compares prompts or chat models.

### 4. Multi-run matrix comparison

- **Modules:** `src/rageval/compare.py`, `src/rageval/cli.py`
- **Goal:** Add a `rageval matrix` command to compare N evaluation reports against one baseline in a single table (key retrieval/reranking metrics, deltas, p95 latency, and cost), useful when benchmarking several embedding models, rerankers, or chunking strategies side by side.

### 5. Resilience metrics and retrieval filter-leakage checks

- **Modules:** `src/rageval/models.py`, `src/rageval/evaluator.py`
- **Goal:** Track optional reranker fallback/timeout flags on `RunEntry` and support optional negative constraints on `GoldenCase` (such as `forbidden_document_ids` or eligibility/validity metadata) to catch metadata-filter leaks during retrieval.

---

## Non-goals

To stay fast, predictable, and easy for coding agents to operate, RAGEval intentionally does not plan to add:

- Built-in LLM API clients, API-key management, or internal LLM-as-a-judge executors.
- Embedded vector databases, document parsers for binary formats (PDF/DOCX), or hosted server daemons.
