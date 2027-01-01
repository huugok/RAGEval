# RAGEval

[![CI](https://github.com/huugok/RAGEval/actions/workflows/ci.yml/badge.svg)](https://github.com/huugok/RAGEval/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Dependencies: Pydantic](https://img.shields.io/badge/runtime%20deps-pydantic%20only-0A7E8C.svg)](pyproject.toml)
[![Zero API Keys](https://img.shields.io/badge/LLM%20API%20keys-none-2ea44f.svg)](#why-rageval)

Deterministic RAG evaluation for coding agents. Measure retrieval and reranking from any stack with zero API keys, while your coding model builds the golden dataset and reviews the written answers.

---

## Why RAGEval

Most RAG evaluation frameworks wrap a second set of LLM API keys to synthesize questions and judge answers. When you already work with a coding agent (Claude Code, Codex, Cursor, Antigravity), that extra layer adds cost, flakiness, and vendor glue you do not need.

RAGEval splits the job cleanly:

- **Your coding model** reads your documentation, drafts the golden dataset (questions plus the exact excerpts needed to answer them), and evaluates the written RAG answers directly in your session.
- **RAGEval** validates every excerpt against the corpus, matches retrieved and reranked chunks independently of chunking, computes retrieval and reranking metrics, runs paired bootstrap A/B tests, and separates retrieval failures from generation failures.

It runs 100% offline with a single runtime dependency (`pydantic`).

```mermaid
flowchart LR
    Docs["Documentation corpus"] --> Inspect["rageval corpus inspect"]
    Inspect --> Agent1["Your coding model<br/>drafts golden.jsonl"]
    Agent1 --> Validate["rageval dataset validate & freeze"]
    RAG["Your RAG pipeline<br/>(any language or stack)"] --> Run["results.jsonl"]
    Validate --> Eval["rageval evaluate"]
    Run --> Eval
    Eval --> Compare["rageval compare<br/>paired bootstrap A/B"]
    Validate --> Prep["rageval answers prepare"]
    Run --> Prep
    Prep --> Agent2["Your coding model<br/>scores answers"]
    Agent2 --> Import["rageval answers import<br/>retrieval vs generation attribution"]
    Eval --> Import
```

---

## 30-second quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/huugok/RAGEval.git
cd RAGEval

uv sync --all-groups
bash examples/quickstart/run_quickstart.sh
```

The quickstart validates the 10-case Spanish sample dataset in [`datasets/golden/`](datasets/golden/), evaluates a baseline and an improved RAG run, runs a paired bootstrap comparison, prepares the answer review packet, and prints the final report:

```markdown
| Metric          | Retrieval | Reranking |  Delta |
| --------------- | --------: | --------: | -----: |
| MRR             |     0.812 |     1.000 | +0.188 |
| Span Recall@1   |     0.312 |     0.688 | +0.375 |
| Hit@1           |     0.625 |     1.000 | +0.375 |
| Full Coverage@2 |     0.375 |     1.000 | +0.625 |
| nDCG@2          |     0.549 |     0.885 | +0.336 |
| nDCG@3          |     0.705 |     0.885 | +0.179 |
```

And `rageval compare` summarizes the A/B run:

```json
{
  "overall_verdict": "improved",
  "summary": "Overall improved on reranking (K=3): mrr: +0.125 (tie), recall_at_3: +0.062 (tie), ndcg_at_3: +0.164 (improved)",
  "paired_cases": 8,
  "top_improved_case_ids": ["q01", "q05", "q03", "q02", "q04", "q07", "q08"],
  "top_regressed_case_ids": []
}
```

---

## Workflow in 4 steps

Every command prints a single JSON object to `stdout` (except `answers prepare --format md` without `--output`) and structured JSON errors to `stderr`.

### 1. Build and freeze a golden dataset

Let your coding model inspect the corpus, write `golden.jsonl` with verbatim `text` excerpts in `gold_spans` (no manual character counting), resolve exact offsets, and freeze the dataset:

```bash
rageval corpus inspect ./docs --max-passages 100

rageval dataset validate golden.jsonl --corpus ./docs \
  --resolve-offsets --output golden.resolved.jsonl --strict

rageval dataset freeze golden.resolved.jsonl --corpus ./docs \
  --output datasets/v1 --split 60/40 --seed 7
```

Omit `--split` on small corpora to write a single `datasets/v1/golden.jsonl` plus a SHA-256 `manifest.json`.

### 2. Dump your RAG outputs to `results.jsonl`

Run a small script in whatever language your RAG uses (Python, TypeScript, Go, LangChain, LlamaIndex, pgvector, Qdrant) and emit one JSON line per golden question:

```json
{
  "case_id": "q01",
  "retrieved": [
    {"text": "La póliza cubre daños por agua hasta 1000 EUR.", "document_id": "policy", "chunk_id": "c1", "score": 0.82}
  ],
  "reranked": [
    {"text": "La póliza cubre daños por agua hasta 1000 EUR.", "document_id": "policy", "chunk_id": "c1", "score": 0.96}
  ],
  "answer": "La póliza cubre daños por agua hasta 1.000 €.",
  "retrieval_ms": 17.1,
  "rerank_ms": 30.5
}
```

- `reranked` is optional. When present, RAGEval scores both stages and computes exact pre- vs post-rerank deltas (`delta_mrr`, `delta_ndcg_at_k`, `promoted_to_top1`, `lost_in_rerank_case_ids`).
- `answer` is optional. When present, `rageval answers prepare` packages it for your coding model to score.

### 3. Measure retrieval and reranking, then compare A/B

```bash
rageval evaluate --dataset datasets/v1/dev.jsonl --run runs/baseline.jsonl \
  --k 1,3,5,10 --output reports/baseline.json --md reports/baseline.md

rageval compare reports/baseline.json reports/candidate.json --min-effect 0.02
```

| Metric | What it catches |
| --- | --- |
| **Span Recall@K** | Fraction of required documentation excerpts covered in top-K. Finding 1 of 2 excerpts scores `0.50`, not `1.00`. |
| **Hit@K** | Whether at least one required excerpt appears in top-K. |
| **Full Coverage@K** | Whether every required excerpt for a multi-part question appears in top-K. |
| **MRR** | How high the first relevant chunk ranks. |
| **Document-aware nDCG@K** | Ranking quality bounded in `[0, 1]` that ignores duplicate chunks and respects single-doc vs multi-doc span layout. |
| **Precision@K** | Context noise in the top-K slots sent to generation. |
| **Pre vs Post Rerank Deltas** | Gains, regressions, `promoted_to_top1`, and `lost_in_rerank_case_ids`. |

### 4. Review answers with your coding model

Export a compact Markdown or JSON bundle showing each question, its golden excerpts, the retrieved chunks (tagged `GOLD` or `noise`), and the RAG's answer:

```bash
rageval answers prepare --dataset datasets/v1/dev.jsonl --run runs/candidate.jsonl \
  --format md --output reports/review.md
```

Score the answers into `reports/reviews.jsonl` using the 0-2 rubric (`correctness`, `faithfulness`, `completeness`, `verdict`) and merge them into the report:

```bash
rageval answers import --report reports/candidate.json \
  --reviews reports/reviews.jsonl \
  --output reports/candidate.json --md reports/candidate.md
```

The report cross-references answer failures against retrieval coverage to separate `retrieval_miss_and_answer_fail` (fix retrieval) from `retrieval_ok_but_answer_fail` (fix generation).

---

## Use with your coding agent

RAGEval ships a ready-to-use agent skill at [`skills/rageval/SKILL.md`](skills/rageval/SKILL.md) and a machine-readable discovery command:

```bash
rageval manifest
```

`rageval manifest` prints the full workflow, exit codes (`0` ok, `2` validation, `3` runtime, `4` not found), and JSON Schemas for `GoldenCase`, `RunEntry`, and `AnswerReview`. To give your agent the full decision procedure, copy or symlink `skills/rageval/SKILL.md` into your project's `.agents/skills/rageval/SKILL.md`.

---

## Python API

All CLI operations are also exposed as typed Python functions:

```python
from rageval import GoldenDataset, compare_reports, evaluate_run, load_run_entries

dataset = GoldenDataset.load("datasets/golden/golden.jsonl")
baseline = evaluate_run(
    dataset, load_run_entries("examples/quickstart/baseline_run.jsonl"), ks=(1, 2, 3)
)
candidate = evaluate_run(
    dataset, load_run_entries("examples/quickstart/candidate_run.jsonl"), ks=(1, 2, 3)
)
diff = compare_reports(baseline, candidate, min_effect=0.02)

print(diff.overall_verdict, diff.summary)
```

---

## Repository layout

```text
src/rageval/
  cli.py           Single JSON-first `rageval` CLI
  models.py        Pydantic v2 contracts and JSON schemas
  corpus.py        Symlink-safe corpus inspection and heading-aware passages
  text.py          Deterministic text normalization (accents, currency, units)
  relevance.py     Chunking-independent span overlap and offset auto-resolution
  dataset.py       Validation, anti-copying/duplicate checks, coverage, freeze
  metrics.py       Span Recall@K, Hit@K, Full Coverage@K, MRR, nDCG@K, Precision@K
  evaluator.py     Retrieval + reranking evaluation, deltas, diagnostics, Markdown report
  stats.py         Stdlib-only deterministic bootstrap CI and paired bootstrap test
  compare.py       Statistical A/B comparison between evaluation reports
  answers.py       Answer review bundle preparation and score import with root-cause attribution
  errors.py        Typed errors and exit codes
skills/rageval/    Agent skill (`SKILL.md`) for coding models
datasets/golden/   Sample 6-document Spanish corpus and 10-case golden dataset
examples/quickstart/ Self-contained offline quickstart
docs/              Guides, CLI reference, methodology, and architecture
tests/             Offline automated test suite
```

---

## Documentation

- [Getting started](docs/GETTING_STARTED.md)
- [CLI reference](docs/CLI_REFERENCE.md)
- [Evaluation methodology](docs/EVALUATION_METHODOLOGY.md)
- [Agent interface](docs/AGENT_INTERFACE.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Roadmap](docs/ROADMAP.md)
- [Agent skill](skills/rageval/SKILL.md)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## License

Released under the [MIT License](LICENSE).
