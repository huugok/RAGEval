#!/usr/bin/env bash
set -euo pipefail

# Self-contained offline quickstart for RAGEval / Ival.
# Requires zero API keys, zero external services, and leaves the repo clean
# when RAGEVAL_HOME points to a temporary directory.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [[ -z "${RAGEVAL_HOME:-}" ]]; then
  RAGEVAL_HOME="$(mktemp -d)"
  trap 'rm -rf "$RAGEVAL_HOME"' EXIT
fi
export RAGEVAL_HOME

echo "Using isolated RAGEVAL_HOME=$RAGEVAL_HOME"

echo "1) Checking Ival manifest..."
uv run --offline ival manifest >/dev/null

echo "2) Initializing project 'demo'..."
uv run --offline ival projects init demo \
  --corpus datasets/golden/documents \
  --language es

echo "3) Synthesizing deterministic candidate cases (no LLM API keys)..."
uv run --offline ival datasets synthesize demo --n 8 --seed 7

echo "4) Validating gold spans..."
uv run --offline ival datasets validate demo

echo "5) Approving validated cases..."
DECISIONS_JSON="$(uv run --offline ival datasets review demo | uv run --offline python -c '
import json, sys
pending = json.load(sys.stdin)["pending"]
print(json.dumps([{"id": item["id"], "status": "accepted", "by": "quickstart"} for item in pending]))
')"
uv run --offline ival datasets review demo --decisions-json "$DECISIONS_JSON"

echo "6) Freezing immutable dev/test splits..."
uv run --offline ival datasets freeze demo --split 60/40 --seed 7

echo "7) Registering local reference RAG system..."
uv run --offline ival systems register \
  --id local-ref \
  --name "Local Reference RAG" \
  --kind local \
  --config-json '{"source_dir":"datasets/golden/documents","storage_backend":"memory"}'

echo "8) Running parameter sweep on dev split..."
uv run --offline ival sweep \
  --matrix examples/local_quickstart/candidates.yaml \
  --project demo \
  --split dev

echo "9) Printing project leaderboard..."
uv run --offline ival leaderboard --project demo

echo "10) Printing formatted summary..."
uv run --offline ival tui --view overview --project demo --print
