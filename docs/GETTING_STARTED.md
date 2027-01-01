# Getting Started

## Requirements

- Python **3.12+**
- [uv](https://docs.astral.sh/uv/) (or any standard Python virtual environment)

RAGEval has a single runtime dependency (`pydantic`) and needs **zero API keys**.

## Install

```bash
git clone https://github.com/huugok/RAGEval.git
cd RAGEval
uv sync --all-groups
```

Verify the CLI:

```bash
uv run rageval --version
uv run rageval manifest
```

## Run the Offline Quickstart

```bash
bash examples/quickstart/run_quickstart.sh
```

## Use with Your Own RAG Project

1. Point your coding agent at `skills/rageval/SKILL.md` (or run `rageval manifest`).
2. Inspect your docs: `rageval corpus inspect /path/to/your/docs`.
3. Have your coding agent write `golden.jsonl` (questions + verbatim `gold_spans` from the docs).
4. Validate and freeze:
   ```bash
   rageval dataset validate golden.jsonl --corpus /path/to/your/docs --resolve-offsets --output golden.resolved.jsonl --strict
   rageval dataset freeze golden.resolved.jsonl --corpus /path/to/your/docs --output datasets/v1
   ```
5. Dump your RAG's retrieval/reranking/answer outputs into `runs/baseline.jsonl` (one `RunEntry` per line).
6. Evaluate retrieval & reranking:
   ```bash
   rageval evaluate --dataset datasets/v1/golden.jsonl --run runs/baseline.jsonl --output reports/baseline.json --md reports/baseline.md
   ```
7. Review generated answers with your coding model:
   ```bash
   rageval answers prepare --dataset datasets/v1/golden.jsonl --run runs/baseline.jsonl --format md --output reports/review.md
   # Score answers into reports/reviews.jsonl, then merge:
   rageval answers import --report reports/baseline.json --reviews reports/reviews.jsonl --output reports/baseline.json --md reports/baseline.md
   ```
