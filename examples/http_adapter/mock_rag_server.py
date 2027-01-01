"""Minimal external HTTP RAG server implementing the Ival HTTP adapter contract.

Uses only Python's standard library (zero FastAPI/Uvicorn dependency).

Run locally with:
    uv run python examples/http_adapter/mock_rag_server.py
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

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


def handle_retrieve(payload: dict[str, Any]) -> dict[str, Any]:
    query = str(payload.get("query", ""))
    top_k = max(1, min(100, int(payload.get("top_k", 5))))
    terms = {word.casefold().strip("¿?.,!") for word in query.split() if word}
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
            for score, doc in scored[:top_k]
        ]
    }


def handle_generate(payload: dict[str, Any]) -> dict[str, Any]:
    evidence = list(payload.get("evidence") or [])
    if not evidence:
        return {
            "text": "No hay evidencia disponible para responder.",
            "citations": [],
            "confidence": 0.0,
            "abstained": True,
            "provider": "mock-http",
            "usage": {"prompt_tokens": 10, "completion_tokens": 8, "cost_usd": 0.0},
        }
    top = evidence[0]
    chunk_id = str(top["chunk_id"])
    score = float(top.get("score", 0.5))
    return {
        "text": f"{top['text']} [{chunk_id}]",
        "citations": [chunk_id],
        "confidence": max(0.5, min(1.0, score)),
        "abstained": False,
        "provider": "mock-http",
        "usage": {"prompt_tokens": 32, "completion_tokens": 18, "cost_usd": 0.0},
    }


class MockRAGHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if self.path == "/retrieve":
            self._send_json(200, handle_retrieve(payload))
            return
        if self.path == "/generate":
            self._send_json(200, handle_generate(payload))
            return
        self._send_json(404, {"error": "not found"})

    def log_message(self, format: str, *args: Any) -> None:
        return


def make_server(host: str = "127.0.0.1", port: int = 8010) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), MockRAGHandler)


if __name__ == "__main__":
    server = make_server()
    print("Mock external RAG listening on http://127.0.0.1:8010")
    server.serve_forever()
