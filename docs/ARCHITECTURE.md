# Architecture

## System context

RAGEval ingests local documents (plain text, Markdown and structured text),
builds a hybrid index, and answers queries with grounded, cited responses.
It runs fully offline by default; external providers are optional adapters.

```
          ┌────────────┐   ┌──────────────┐   ┌───────────┐
sources → │ ingestion  │ → │ processing   │ → │ indexing  │
          │ hash/dedup │   │ chunking     │   │ BM25+vector│
          └────────────┘   └──────────────┘   └─────┬─────┘
                                                    │
          ┌────────────┐   ┌──────────────┐   ┌─────▼─────┐
answer ←  │ generation │ ← │ reranking    │ ← │ retrieval │
          │ cite/abstain│   │ filter/top-N │   │ hybrid    │
          └────────────┘   └──────────────┘   └───────────┘
```

## Layers and responsibilities

| Layer | Responsibility | Main types |
|---|---|---|
| `domain` | Immutable contracts shared by all layers | `Document`, `Chunk`, `EmbeddedChunk`, `SearchHit`, `Evidence`, `Answer` |
| `ingestion` | Source connectors, content hashing, dedup, lifecycle | `SourceConnector`, `LocalDirectoryConnector`, `IngestionPipeline` |
| `processing` | Parse + structural/semantic chunking, metadata inheritance | `DocumentParser`, `ChunkingStrategy`, `HeadingAwareChunker` |
| `indexing` | Embeddings, lexical index, vector index, persistence | `EmbeddingProvider`, `LexicalIndex`, `VectorIndex`, `IndexStore` |
| `retrieval` | Semantic / lexical / hybrid search, filters, top-K | `RetrievalStrategy`, `RetrievalService` |
| `reranking` | Re-score candidates, select context | `Reranker`, `LexicalReranker`, `CohereReranker` |
| `generation` | Prompt/context construction, grounded answer, citations, abstention | `LLMProvider`, `GroundedGenerator` |
| `evaluation` | Golden datasets, retrieval/answer metrics, benchmarks | `EvaluationRunner`, metric functions |
| `api` | HTTP interface, request validation, error mapping | FastAPI app + Pydantic schemas |

Rules:

1. Dependencies point **inwards**: higher layers depend on `domain` protocols,
   never on a concrete provider from another layer.
2. Providers are injected via configuration. Tests use deterministic local
   providers; production can swap in real APIs without changing pipeline code.
3. All public boundaries validate data with Pydantic models.
4. Every operation emits structured logs with a correlation/query ID.

## Data model

- `Document(id, source_uri, title, content, metadata, content_hash, version)`
  — `id` is derived from the normalized source URI; `version` from the content
  hash. Re-ingesting unchanged content is a no-op.
- `Chunk(id, document_id, text, metadata, section_path, ordinal)` — `id` is
  `sha256(document_id | ordinal | text)`, stable across reindexing.
- `EmbeddedChunk(chunk, vector)` — vector dimension is fixed by the provider.
- `SearchHit(chunk, score, scores_by_strategy)` — preserves the score breakdown
  for debugging and evaluation.
- `Evidence(hit, rerank_score)` and `Answer(text, citations, confidence, abstained)`.

## Retrieval pipeline

1. Resolve query filters (metadata, document IDs).
2. Run lexical BM25 and vector cosine search over the candidate pool (`candidate_k`).
3. Fuse rankings with Reciprocal Rank Fusion (`rrf_k`, `hybrid_alpha`).
4. Rerank top candidates; drop those below `min_rerank_score`.
5. Build context up to `max_context_chars`, preserving chunk identity.
6. Generate grounded answer; attach citations to chunk IDs and source URIs.
7. If evidence is weak, ambiguous or conflicting, abstain with an explanation.

## Indexing and consistency

- The index stores documents, chunks, BM25 statistics and vectors together in
  one versioned snapshot to avoid partial state.
- `IndexStore.upsert_document` removes old chunks of a document before adding
  the new ones atomically (write-then-replace snapshot).
- A manifest records provider names/models/dimensions and the content hashes of
  indexed documents. A mismatch with the active configuration is rejected
  rather than silently returning wrong vectors.

## Evaluation

A golden dataset contains queries with relevant chunk/document IDs and expected
answer facts. The runner produces retrieval metrics (Recall@K, Precision@K, MRR,
nDCG@K), answer metrics (faithfulness, citation correctness), latency and
estimated cost. Results are versioned as JSON so regressions are visible.

## Security and privacy

- No document content is sent to external providers in the default configuration.
- External adapters are opt-in, log only metadata (never document text), and
  document their data retention posture in their ADR.
- API keys are read from environment variables only; `.env` is gitignored.
- HTTP service binds to localhost by default and has no authentication in local
  mode; deployment must place it behind an authenticated gateway.

## Known limitations / next steps

- The Postgres + pgvector adapter is implemented (ADR-0004), but vector
  similarity is computed in NumPy over vectors loaded from PostgreSQL; moving
  the search into SQL with an ANN index is the scaling path.
- The extractive LLM provider is a deterministic baseline, not a generative
  model. Real generation uses the OpenAI-compatible adapter.
- Semantic quality of the hashing embedding provider is a baseline; replace it
  with a trained embedding model for production quality.
- Chunking parameters are not yet part of the index manifest (ADR-0006).
- The HTTP API has no built-in authentication; it must be protected at the
  gateway in any shared deployment.
