# RAGEval / Ival — Agent Instructions

Machine-first RAG evaluation platform. All `ival` commands emit JSON to stdout and errors to stderr.

## Quick Workflow
1. `ival manifest` — discover capabilities, workflow commands, and exit codes.
2. `ival projects init <id> --corpus <dir> --language es` — create an isolated project workspace.
3. `ival datasets synthesize <id> --n 150 --generator-json '<ModelSpec>' --max-cost-usd 3` — generate candidate cases.
4. `ival datasets validate <id>` and `ival datasets review <id>` — verify spans and record human/agent review decisions (`gold_spans`, `reference_answer`, `required_facts`).
5. `ival datasets freeze <id> --split 60/40 --seed 7` — lock immutable `dev`/`test` splits.
6. `ival models register --from-file models.yaml` (or `--id ... --role ... --preset ...`) — register reusable model profiles for `embedding`, `reranker`, `llm`, and `judge`.
7. `ival sweep --matrix candidates.yaml --project <id> --split dev --dry-run` then `--max-cost-usd <budget> --run-judge` — evaluate embeddings/dimensions, rerankers, and LLMs/effort on quality, cost, and latency (supports profile aliases and lightweight overrides).
8. `ival compare <baseline_id> <candidate_id>` — paired bootstrap comparison with wins/losses/ties.

## Rules
- Never store raw API keys in configs or commands; always use `api_key_env` referencing environment variables.
- Never modify a frozen dataset (`datasets/v1/`); create a new project/version if cases must change.
- Use `comparison_mode: fixed_retrieval` (with `retrieval_system_id`) to isolate LLM generation quality from retrieval variance.
- Calibrate LLM judges against 30 human-labeled cases (`ival judge calibrate`) before trusting judge-weighted scores.
- Run `uv run --offline pytest -q`, `uv run --offline ruff check src tests`, and `uv run --offline mypy src` after code changes.
