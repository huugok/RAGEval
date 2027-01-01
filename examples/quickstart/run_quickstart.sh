#!/usr/bin/env bash
set -euo pipefail

# Self-contained offline quickstart for RAGEval.
# Zero API keys, zero external services, leaves the repo clean via a temporary directory.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

WORK_DIR="${RAGEVAL_DEMO_DIR:-$(mktemp -d)}"
if [[ -z "${RAGEVAL_DEMO_DIR:-}" ]]; then
  trap 'rm -rf "$WORK_DIR"' EXIT
fi

echo "Using workspace: $WORK_DIR"

echo "1) Checking rageval manifest..."
uv run --offline rageval manifest >/dev/null

echo "2) Inspecting corpus documents and passages..."
uv run --offline rageval corpus inspect datasets/golden/documents --max-passages 10 >/dev/null

echo "3) Validating golden dataset & resolving exact character offsets..."
uv run --offline rageval dataset validate datasets/golden/golden.jsonl \
  --corpus datasets/golden/documents \
  --resolve-offsets \
  --output "$WORK_DIR/golden.resolved.jsonl" \
  --strict

echo "4) Freezing immutable golden dataset..."
uv run --offline rageval dataset freeze "$WORK_DIR/golden.resolved.jsonl" \
  --corpus datasets/golden/documents \
  --output "$WORK_DIR/frozen_v1"

echo "5) Evaluating baseline RAG run (retrieval + reranking)..."
uv run --offline rageval evaluate \
  --dataset "$WORK_DIR/frozen_v1/golden.jsonl" \
  --run examples/quickstart/baseline_run.jsonl \
  --k 1,2,3 \
  --output "$WORK_DIR/baseline_report.json" \
  --md "$WORK_DIR/baseline_report.md" >/dev/null

echo "6) Evaluating candidate RAG run (improved retrieval + reranker)..."
uv run --offline rageval evaluate \
  --dataset "$WORK_DIR/frozen_v1/golden.jsonl" \
  --run examples/quickstart/candidate_run.jsonl \
  --k 1,2,3 \
  --output "$WORK_DIR/candidate_report.json" \
  --md "$WORK_DIR/candidate_report.md" >/dev/null

echo "7) Comparing baseline vs candidate (paired bootstrap)..."
uv run --offline rageval compare \
  "$WORK_DIR/baseline_report.json" \
  "$WORK_DIR/candidate_report.json" \
  --output "$WORK_DIR/comparison.json"

echo "8) Preparing answer review bundle for the developer's coding model..."
uv run --offline rageval answers prepare \
  --dataset "$WORK_DIR/frozen_v1/golden.jsonl" \
  --run examples/quickstart/candidate_run.jsonl \
  --format md \
  --output "$WORK_DIR/review_bundle.md"

echo "9) Importing developer-model answer reviews into the final report..."
uv run --offline rageval answers import \
  --report "$WORK_DIR/candidate_report.json" \
  --reviews examples/quickstart/answer_reviews.jsonl \
  --output "$WORK_DIR/candidate_final.json" \
  --md "$WORK_DIR/candidate_final.md" >/dev/null

echo ""
cat "$WORK_DIR/candidate_final.md"
