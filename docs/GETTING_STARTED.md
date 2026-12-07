# Getting Started

## Prerequisites

- **Python 3.12+** (tested on 3.12 and 3.13)
- **[uv](https://docs.astral.sh/uv/)** for dependency and environment management
- *(Optional)* Docker & Docker Compose for containerized execution or PostgreSQL + pgvector

## Installation

### From a Git clone (recommended for contributors)

```bash
git clone https://github.com/huugok/RAGEval.git
cd RAGEval

uv sync --all-groups
uv run ival --help
uv run rageval --help
```

### Optional extras

- **Local HuggingFace / SentenceTransformers embeddings and cross-encoder rerankers:**

  ```bash
  uv sync --extra embeddings
  ```

- **PostgreSQL + pgvector storage backend:**

  ```bash
  uv sync --extra postgres
  ```

- **Install as a package from a local wheel or git URL:**

  ```bash
  pip install .
  # or with uv:
  uv tool install .
  ```

## First Evaluation (Zero API Keys)

Run the self-contained offline quickstart:

```bash
bash examples/local_quickstart/run_quickstart.sh
```

To persist the workspace under `./.rageval-demo` and inspect the outputs:

```bash
RAGEVAL_HOME=./.rageval-demo bash examples/local_quickstart/run_quickstart.sh
RAGEVAL_HOME=./.rageval-demo uv run ival experiments list
RAGEVAL_HOME=./.rageval-demo uv run ival tui --view overview --project demo --print
```

## Docker

Build and start the HTTP API locally (bound to `127.0.0.1:8000`):

```bash
docker compose up --build
```

With PostgreSQL + pgvector:

```bash
docker compose --profile postgres up --build
```

## Troubleshooting

- **`interactive TUI requires the curses module`:** On Windows or minimal Python builds without `curses`, pass `--print` to `ival tui` (or pipe stdout, which automatically selects `--print` mode).
- **`environment variable 'OPENAI_API_KEY' is not set`:** External model profiles validate `api_key_env` early. Export the referenced environment variable, or pass `--allow-missing-env` to `ival models register` when pre-registering profiles.
- **`unanswerable case matches corpus terms` during `ival datasets validate`:** Template-synthesized unanswerable cases are checked against corpus vocabulary; rejected cases are automatically excluded before `ival datasets freeze`.
