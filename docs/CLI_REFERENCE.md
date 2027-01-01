# CLI Reference (`rageval`)

All commands print structured JSON to `stdout` (except `answers prepare --format md` without `--output`) and JSON error payloads to `stderr`.

Exit codes: `0` success · `2` validation error · `3` runtime error · `4` not found.

## `rageval manifest`

Prints capabilities, recommended workflow, JSON schemas (`GoldenCase`, `RunEntry`, `AnswerReview`), and exit codes.

## `rageval corpus inspect <corpus_dir>`

Lists readable text documents (`.md`, `.markdown`, `.mdx`, `.txt`, `.rst`), SHA-256 hashes, and heading-aware passages with exact `(start, end)` character offsets.

Options:
- `--doc <id>` — inspect a single document by `document_id`, relative path, or stem.
- `--max-passages <N>` — cap returned passages (default `50`).
- `--min-chars <N>` — skip tiny blocks shorter than N characters (default `20`).

## `rageval dataset validate <dataset.jsonl> --corpus <corpus_dir>`

Verifies every `gold_span` exists in the corpus, flags near-duplicate questions and passage-copying queries, and reports corpus document coverage.

Options:
- `--resolve-offsets` — locate exact `(start, end)` offsets for literal `text` excerpts.
- `--output <path>` — write the validated/resolved JSONL file (refuses if errors exist).
- `--strict` — exit with code `2` when `valid` is `false`.

## `rageval dataset coverage <dataset.jsonl> --corpus <corpus_dir>`

Reports document coverage ratio, uncovered document IDs, multi-span count, and counts by type/difficulty.

## `rageval dataset freeze <dataset.jsonl> --corpus <corpus_dir> --output <dir>`

Validates, resolves exact offsets, and writes an immutable frozen dataset + `manifest.json` with SHA-256 hashes. Refuses to overwrite an already frozen directory.

Options:
- `--split <dev>/<test>` — optional stratified split by case type (e.g. `60/40`), writing `dev.jsonl` and `test.jsonl`; omit to write a single `golden.jsonl`.
- `--seed <int>` — deterministic split seed (default `7`).

## `rageval evaluate --dataset <golden.jsonl> --run <results.jsonl>`

Evaluates retrieval and (when present in the run) reranking metrics, pre- vs post-rerank deltas, breakdowns by type/difficulty, latency p50/p95, and deterministic diagnostics.

Options:
- `--corpus <dir>` — optional corpus root (needed only if `gold_spans` omit `text` and rely on offsets).
- `--k <list>` — comma-separated K cutoffs (default `1,3,5,10`).
- `--overlap <float>` — normalized span overlap threshold in `(0, 1]` (default `0.6`).
- `--output <report.json>` — write full `EvaluationReport` JSON.
- `--md <report.md>` — write concise Markdown summary.

## `rageval compare <baseline_report.json> <candidate_report.json>`

Runs paired bootstrap significance tests (95% CI, p-value, wins/losses/ties) across retrieval, reranking (if present in both), and imported answer scores (if present in both).

Options:
- `--min-effect <float>` — minimum absolute delta to declare `improved`/`regressed` (default `0.02`).
- `--seed <int>` — deterministic bootstrap seed (default `7`).
- `--output <diff.json>` — save `ComparisonReport` JSON.

## `rageval answers prepare --dataset <golden.jsonl> --run <results.jsonl>`

Packages questions with answers alongside their `gold_excerpts`, `key_points`, top `context_used` (each tagged `matches_gold`), and a 0–2 evaluation rubric for the developer's coding model.

Options:
- `--corpus <dir>` — optional corpus root for offset-only spans.
- `--overlap <float>` — span overlap threshold (default `0.6`).
- `--max-context <N>` — max context chunks included per case (default `5`).
- `--format json|md` — output format (default `json`).
- `--output <path>` — write bundle to file.

## `rageval answers import --report <report.json> --reviews <reviews.jsonl>`

Validates `AnswerReview` JSONL lines written by the developer's coding model, merges them into the `EvaluationReport`, and computes aggregate answer quality + retrieval-vs-generation root-cause attribution.

Options:
- `--output <report.json>` — save updated `EvaluationReport` JSON.
- `--md <report.md>` — write updated Markdown summary.
