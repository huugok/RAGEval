"""Minimal external HTTP RAG server implementing the Ival HTTP adapter contract.

Run locally with:
    uv run uvicorn examples.http_adapter.mock_rag_server:app --port 8010
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Mock External RAG", version="0.1.0")

DOCUMENTS: list[dict[str, str]] = [
    {
        "chunk_id": "policy-water-01",
        "document_id": "policy.md",
        "text": "La póliza estándar cubre daños por agua hasta 3000 EUR por siniestro.",
        "source_uri": "datasets/golden/documents/policy.md",
    },
    {
        "chunk_id": "expenses-travel-01",
        "document_id": "expenses.md",
        "text": "Los gastos de viaje se reembolsan en un plazo máximo de 15 días hábiles.",
        "source_uri": "datasets/golden/documents/expenses.md",
    },
]


class RetrieveRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=100)
    filters: dict[str, str] = Field(default_factory=dict)
    models: dict[str, Any] = Field(default_factory=dict)


class EvidenceItem(BaseModel):
    chunk_id: str
    text: str
    document_id: str = ""
    score: float = 0.0


class GenerateRequest(BaseModel):
    query: str
    evidence: list[EvidenceItem]
    models: dict[str, Any] = Field(default_factory=dict)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/retrieve")
def retrieve(request: RetrieveRequest) -> dict[str, Any]:
    terms = {word.casefold().strip("¿?.,!") for word in request.query.split() if word}
    scored: list[tuple[float, dict[str, str]]] = []
    for doc in DOCUMENTS:
        doc_terms = {word.casefold().strip(".,") for word in doc["text"].split()}
        overlap = len(terms & doc_terms)
        score = overlap / max(1, len(terms))
        scored.append((score, doc))
    scored.sort(key=lambda pair: (-pair[0], pair[1]["chunk_id"]))
    return {
        "results": [
            {
                "chunk_id": doc["chunk_id"],
                "text": doc["text"],
                "score": round(score, 4),
                "document_id": doc["document_id"],
                "source_uri": doc["source_uri"],
                "metadata": {"source": "mock"},
            }
            for score, doc in scored[: request.top_k]
        ]
    }


@app.post("/generate")
def generate(request: GenerateRequest) -> dict[str, Any]:
    if not request.evidence:
        return {
            "text": "No hay evidencia disponible para responder.",
            "citations": [],
            "confidence": 0.0,
            "abstained": True,
            "provider": "mock-http",
            "usage": {"prompt_tokens": 10, "completion_tokens": 8, "cost_usd": 0.0},
        }
    top = request.evidence[0]
    return {
        "text": f"{top.text} [{top.chunk_id}]",
        "citations": [top.chunk_id],
        "confidence": max(0.5, min(1.0, top.score)),
        "abstained": False,
        "provider": "mock-http",
        "usage": {"prompt_tokens": 32, "completion_tokens": 18, "cost_usd": 0.0},
    }
