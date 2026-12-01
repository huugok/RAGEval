"""End-to-end evaluation of an external HTTP RAG system."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from rageval.platform.models import ExperimentConfig, SystemSpec
from rageval.platform.service import IvalPlatform

ROOT = Path(__file__).resolve().parents[1]
CORPUS = {
    "c1": ("policy.md", "La póliza cubre daños por agua hasta 1000 EUR."),
    "c2": ("incident-response.md", "Los incidentes críticos se notifican en 1 hora."),
    "c3": ("expenses.md", "El reembolso de viajes se procesa en 10 días."),
}


def make_handler() -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            return

        def _send(self, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self._send({"status": "ok"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            request = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/retrieve":
                query = str(request.get("query", "")).casefold()
                terms = [term for term in query.split() if len(term) > 3]
                scored = [
                    {
                        "chunk_id": chunk_id,
                        "text": text,
                        "score": float(len(terms)),
                        "document_id": "doc",
                        "source_uri": f"file:///{source}",
                    }
                    for chunk_id, (source, text) in CORPUS.items()
                    if any(term in text.casefold() for term in terms)
                ]
                scored.sort(key=lambda item: item["chunk_id"])
                self._send({"results": scored[: int(request.get("top_k", 10))]})
                return
            if self.path == "/generate":
                evidence = request.get("evidence", [])
                if not evidence:
                    self._send({"text": "No lo sé", "abstained": True, "citations": []})
                    return
                first = evidence[0]
                self._send(
                    {
                        "text": f"{first['text']} [{first['chunk_id']}]",
                        "citations": [first["chunk_id"]],
                        "confidence": 0.8,
                        "abstained": False,
                        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "cost_usd": 0.002},
                    }
                )
                return
            self._send({"error": "not_found"})

    return Handler


def test_external_http_system_evaluated_end_to_end(tmp_path: Path) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        platform = IvalPlatform(tmp_path)
        platform.register_system(
            SystemSpec(
                id="external-http",
                name="External HTTP",
                kind="http",
                config={
                    "retrieve_url": f"{base}/retrieve",
                    "generate_url": f"{base}/generate",
                    "health_url": f"{base}/health",
                },
            )
        )
        platform.register_dataset(
            ROOT / "datasets" / "agent" / "workflows.jsonl", dataset_id="workflows"
        )
        assert platform.health("external-http")["healthy"] is True

        result, feedback = platform.run_experiment(
            ExperimentConfig(
                system_id="external-http", dataset_id="workflows", top_k=5, repetitions=1
            )
        )
        assert result.status == "completed"
        assert len(result.cases) == 8
        assert result.metrics["recall_at_k"] > 0
        assert result.metrics["cost_per_query_usd"] > 0
        assert Path(result.artifacts["trace"]).is_file()
        assert feedback.experiment_id == result.experiment_id

        second, _ = platform.run_experiment(
            ExperimentConfig(
                system_id="external-http", dataset_id="workflows", top_k=1, repetitions=1
            )
        )
        comparison = platform.compare(result.experiment_id, second.experiment_id)
        assert "precision_at_k" in comparison.deltas
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
