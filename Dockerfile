FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY datasets ./datasets

RUN pip install --no-cache-dir uv && \
    uv sync --frozen --no-dev --no-editable --extra postgres && \
    ln -s /app/.venv/bin/rageval /usr/local/bin/rageval

ENV PATH="/app/.venv/bin:${PATH}" \
    RAG_STORAGE_BACKEND=json \
    RAG_INDEX_DIR=/data/index \
    RAG_LOG_JSON=true

VOLUME ["/data"]
EXPOSE 8000

CMD ["uvicorn", "rageval.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
