# Integrations

## 1. Connecting an External HTTP RAG System

Ival evaluates any external RAG service that exposes `POST /retrieve` and `POST /generate` (plus an optional `GET /health`). A runnable reference implementation is included in [examples/http_adapter/mock_rag_server.py](../examples/http_adapter/mock_rag_server.py).

### Registering the System

```bash
export MY_RAG_KEY="your-token-if-needed"
uv run ival systems register \
  --id my-http-rag \
  --name "My HTTP RAG" \
  --kind http \
  --capability model_override \
  --config-json '{
    "retrieve_url": "http://127.0.0.1:8010/retrieve",
    "generate_url": "http://127.0.0.1:8010/generate",
    "health_url": "http://127.0.0.1:8010/health",
    "api_key_env": "MY_RAG_KEY",
    "timeout_seconds": 30,
    "retries": 2
  }'
```

- `retrieve_url`, `generate_url`, and `health_url` must use `http://` or `https://` and must not embed `user:pass@` credentials.
- If `api_key_env` is set, Ival sends `Authorization: Bearer <value>` on `/retrieve` and `/generate` requests.
- Omit `--capability model_override` if your service uses fixed internal models; Ival will reject experiments that pass non-default `models` specs unless `model_override` is advertised.

### `POST /retrieve` Contract

**Request:**

```json
{
  "query": "¿Qué cubre la póliza?",
  "top_k": 5,
  "filters": {},
  "models": {
    "embedding": {
      "provider": "openai-compatible",
      "model": "text-embedding-3-small",
      "dimensions": 512
    }
  }
}
```

*(The `models` key is included only when non-default model overrides are configured. `api_key_env`, `family`, and pricing fields are stripped.)*

**Response:**

```json
{
  "results": [
    {
      "chunk_id": "policy-water-01",
      "text": "La póliza estándar cubre daños por agua hasta 3000 EUR.",
      "score": 0.92,
      "document_id": "policy.md",
      "source_uri": "datasets/golden/documents/policy.md",
      "metadata": {"section": "Cobertura"}
    }
  ]
}
```

### `POST /generate` Contract

**Request:**

```json
{
  "query": "¿Qué cubre la póliza?",
  "evidence": [
    {
      "chunk_id": "policy-water-01",
      "text": "La póliza estándar cubre daños por agua hasta 3000 EUR.",
      "document_id": "policy.md",
      "score": 0.92
    }
  ]
}
```

**Response:**

```json
{
  "text": "La póliza cubre daños por agua hasta 3000 EUR [policy-water-01].",
  "citations": ["policy-water-01"],
  "confidence": 0.88,
  "abstained": false,
  "provider": "my-http-rag",
  "usage": {
    "prompt_tokens": 120,
    "completion_tokens": 24,
    "cost_usd": 0.0002
  }
}
```

---

## 2. External Model Providers & Presets

Ival supports reusable `ModelProfile` definitions (`ival models register --from-file examples/models.example.yaml`) with built-in presets:

| Preset | Role(s) | Default `base_url` | Default `api_key_env` |
| --- | --- | --- | --- |
| `openai` | `embedding`, `llm`, `judge` | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| `openrouter` | `embedding`, `llm`, `judge` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` |
| `ollama` | `embedding`, `llm`, `judge` | `http://127.0.0.1:11434/v1` | *(none)* |
| `cohere` | `reranker` | `https://api.cohere.com` | `COHERE_API_KEY` |
| `hashing` | `embedding` | *(local)* | *(none)* |
| `extractive` | `llm` | *(local)* | *(none)* |
| `cross_encoder` | `reranker` | *(local)* | *(none)* |
| `claude-cli` | `judge` | *(local CLI)* | *(none)* |

### Lightweight Overrides

You can override `dimensions` (for embeddings) or `effort` (for reasoning LLMs/judges) on a registered profile inline:

```bash
uv run ival experiments run \
  --system local-ref \
  --dataset demo-v1-dev \
  --models-json '{"embedding":{"profile":"openai-emb-small-512","dimensions":256},"llm":"openai-gpt4o-mini"}'
```
