# Contributing to RAGEval

Thank you for your interest in contributing to RAGEval. We keep the codebase small, deterministic, and focused on offline RAG evaluation for coding agents.

## Development setup

1. Fork the repository and clone your fork:

   ```bash
   git clone https://github.com/<your-username>/RAGEval.git
   cd RAGEval
   ```

2. Install Python 3.12+ and [uv](https://docs.astral.sh/uv/), then sync dependencies:

   ```bash
   uv sync --all-groups
   ```

3. Run the full verification suite:

   ```bash
   uv run pytest -q
   uv run ruff check src tests
   uv run ruff format --check src tests
   uv run mypy src
   bash examples/quickstart/run_quickstart.sh
   ```

## Design and coding conventions

- **Python 3.12+**, strict typing (`mypy --strict` with `pydantic.mypy`).
- **Formatting and linting:** `ruff` with line length 100 (`E`, `F`, `I`, `UP`, `B`, `SIM`, `RUF`).
- **Zero external LLM calls and minimal dependencies:** RAGEval depends only on `pydantic` at runtime and does not make network calls or wrap external LLM providers.
- **Offline, deterministic tests:** All tests in `tests/` must run offline without API keys or external services.
- **Machine-first JSON CLI:** `rageval` commands emit valid JSON to `stdout` (except `answers prepare --format md` without `--output`) and structured JSON errors to `stderr` with exit codes `0`, `2`, `3`, or `4`.

## Workflow

1. Create a feature branch from `main`:

   ```bash
   git checkout -b feat/short-description
   ```

2. Make your changes and add or update tests in `tests/`.
3. Run the verification suite above.
4. Use conventional commit messages (for example `feat: ...`, `fix: ...`, `docs: ...`).
5. Open a Pull Request describing the motivation, changes, and verification results.

## Pull request expectations

- All CI checks (`lint`, `test` on Python 3.12 and 3.13, and `build-and-smoke`) must pass.
- Update relevant documentation in `docs/`, `README.md`, or `skills/rageval/SKILL.md` when CLI flags, JSONL schemas, or metrics change.
- Keep PRs focused; avoid mixing unrelated refactors with feature or bugfix changes.
