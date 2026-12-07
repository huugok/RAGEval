# External HTTP RAG Adapter Example

This example shows how to evaluate an external RAG service with Ival over HTTP.

## 1. Start the mock RAG server

```bash
uv run uvicorn examples.http_adapter.mock_rag_server:app --host 127.0.0.1 --port 8010
```

## 2. Register the system in Ival

In another terminal:

```bash
export RAGEVAL_HOME=./.rageval-demo
uv run ival systems register \
  --id my-http-rag \
  --name "Mock HTTP RAG" \
  --kind http \
  --config-json '{
    "retrieve_url": "http://127.0.0.1:8010/retrieve",
    "generate_url": "http://127.0.0.1:8010/generate",
    "health_url": "http://127.0.0.1:8010/health",
    "timeout_seconds": 10,
    "retries": 1
  }'

uv run ival systems health my-http-rag
```

If your service requires bearer authentication, pass `"api_key_env": "MY_RAG_TOKEN"` in `--config-json` and export `MY_RAG_TOKEN` in your shell. Never store raw tokens in config JSON.

## 3. Run an evaluation

```bash
uv run ival datasets register datasets/golden/queries.jsonl \
  --id golden-v1 \
  --corpus datasets/golden/documents

uv run ival experiments run --system my-http-rag --dataset golden-v1 --top-k 5
```
