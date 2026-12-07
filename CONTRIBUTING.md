# Contributing to RAGEval / Ival

Thank you for your interest in contributing to RAGEval! We keep the contribution process lightweight and focused on correctness, reproducibility, and clean tests.

## Development Setup

1. Fork the repository and clone your fork:

   ```bash
   git clone https://github.com/<your-username>/RAGEval.git
   cd RAGEval
   ```

2. Install Python 3.12+ and [uv](https://docs.astral.sh/uv/), then sync all dependencies (including `dev`):

   ```bash
   uv sync --all-groups
   ```

3. Verify your local environment passes all checks:

   ```bash
   uv run pytest -q
   uv run ruff check src tests
   uv run mypy src
   ```

## Coding Conventions

- **Python 3.12+**, strict type annotations (`mypy --strict` with `pydantic.mypy`).
- **Formatting & linting:** `ruff` with line length 100 (`E`, `F`, `I`, `UP`, `B`, `SIM`, `RUF`).
- **Deterministic & offline-first tests:** All unit/integration tests in `tests/` must run without paid API keys or live network calls. Mock external HTTP endpoints with `httpx.MockTransport` or FastAPI `TestClient`.
- **No secrets in code or fixtures:** Always reference credentials via `api_key_env` environment variable names.
- **Preserve machine-first JSON output:** `ival` commands (except `ival tui`) must emit valid JSON to `stdout` and errors to `stderr`.

## Workflow

1. Create a feature branch from `main`:

   ```bash
   git checkout -b feat/short-description
   ```

2. Make your changes and add/update tests in `tests/`.
3. Run the full quality suite:

   ```bash
   uv run pytest -q
   uv run ruff check src tests
   uv run mypy src
   ```

4. Use clear, conventional commit messages (e.g., `feat(platform): ...`, `fix(retrieval): ...`, `docs: ...`).
5. Open a Pull Request describing the motivation, changes, and verification steps.

## Pull Request Expectations

- All CI checks (`lint`, `test` on Python 3.12 & 3.13, and `build-and-smoke`) must pass.
- Update relevant documentation in `docs/` or `README.md` if you change CLI flags, API schemas, or configuration variables.
- Keep PRs focused; avoid mixing unrelated refactors with feature or bugfix changes.
