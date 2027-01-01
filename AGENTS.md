# RAGEval — Agent Instructions

Lightweight, zero-API-key RAG evaluation toolkit designed for coding agents.
All `rageval` commands emit JSON to `stdout` (except `answers prepare --format md` without `--output`) and structured JSON errors to `stderr`.

## Core Workflow
1. `rageval manifest` — discover capabilities, workflow, JSON schemas (`GoldenCase`, `RunEntry`, `AnswerReview`), and exit codes (`0` ok, `2` validation, `3` runtime, `4` not found).
2. `rageval corpus inspect <corpus_dir>` — inspect docs, hashes, and passages to draft a golden dataset (`golden.jsonl`) with questions and verbatim documentation excerpts (`gold_spans`).
3. `rageval dataset validate <golden.jsonl> --corpus <corpus_dir> --resolve-offsets --output <resolved.jsonl> --strict` — verify excerpts exist in the corpus, resolve exact character offsets, check anti-copying/duplicates, and report document coverage.
4. `rageval dataset freeze <resolved.jsonl> --corpus <corpus_dir> --output <dir> [--split 60/40 --seed 7]` — write an immutable frozen dataset + SHA-256 manifest.
5. Run the user's RAG pipeline (any language/stack) to emit `results.jsonl` (`case_id`, `retrieved`, optional `reranked`, optional `answer`, optional latencies).
6. `rageval evaluate --dataset <golden.jsonl> --run <results.jsonl> --k 1,3,5,10 --output <report.json> [--md <report.md>]` — compute chunking-independent retrieval & reranking metrics, pre/post-rerank deltas, and diagnostics.
7. `rageval compare <baseline_report.json> <candidate_report.json> --min-effect 0.02` — paired bootstrap A/B comparison with 95% CIs and wins/losses/ties.
8. `rageval answers prepare --dataset <golden.jsonl> --run <results.jsonl> --format md` — review the generated answers directly using your own coding model, then optionally merge scores with `rageval answers import --report <report.json> --reviews <reviews.jsonl> --output <report.json>`.

## Rules
- Never call external LLM APIs from inside RAGEval; the developer's coding model creates the golden dataset and evaluates answer writing.
- Never modify a frozen dataset directory; create a new version directory instead.
- See [skills/rageval/SKILL.md](skills/rageval/SKILL.md) for the complete procedural workflow.
- Run `uv run --offline pytest -q`, `uv run --offline ruff check src tests`, `uv run --offline ruff format --check src tests`, and `uv run --offline mypy src` after code changes.
