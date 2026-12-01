"""FastAPI service for ingestion, querying and evaluation."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from rageval.api.schemas import (
    EvaluateRequest,
    HealthResponse,
    IngestRequest,
    JobStatus,
    QueryRequest,
)
from rageval.api.v1 import create_v1_router
from rageval.config import Settings, get_settings
from rageval.domain import Answer
from rageval.evaluation import EvaluationRunner, GoldenDataset
from rageval.generation import RAGPipeline
from rageval.logging import bind_request_id, configure_logging, get_logger
from rageval.platform.errors import PlatformException

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    pipeline = RAGPipeline(settings)
    jobs: dict[str, JobStatus] = {}
    background_tasks: set[asyncio.Task[None]] = set()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings)
        logger.info("api started", config=settings.public_dict())
        yield
        logger.info("api stopped")

    app = FastAPI(title="RAGEval", version="0.1.0", lifespan=lifespan)
    app.state.pipeline = pipeline
    app.state.settings = settings

    @app.exception_handler(PlatformException)
    async def platform_exception_handler(_: Request, exc: PlatformException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.as_dict())

    app.include_router(create_v1_router())

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            config=settings.public_dict(),
            index=pipeline.store.stats(),
        )

    @app.post("/query", response_model=Answer)
    async def query(request: QueryRequest) -> Answer:
        request_id = str(uuid.uuid4())
        bind_request_id(request_id)
        try:
            return await pipeline.aanswer(
                request.query,
                filters=request.filters,
                top_k=request.top_k,
                mode=request.mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/ingest", response_model=JobStatus)
    async def ingest(request: IngestRequest) -> JobStatus:
        job_id = str(uuid.uuid4())
        jobs[job_id] = JobStatus(job_id=job_id, status="pending")

        async def run() -> None:
            jobs[job_id].status = "running"
            try:
                report, stats = await pipeline.ingest(request.source_dir, prune=request.prune)
                jobs[job_id].status = "completed"
                jobs[job_id].result = {
                    "processed": report.processed,
                    "errors": report.errors,
                    "outcomes": [item.model_dump() for item in report.outcomes],
                    "indexing": stats.model_dump(),
                }
            except (OSError, ValueError) as exc:
                jobs[job_id].status = "failed"
                jobs[job_id].error = str(exc)
                logger.warning("ingest job failed", job_id=job_id, error=str(exc))

        task = asyncio.create_task(run())
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)
        return jobs[job_id]

    @app.get("/ingest/{job_id}", response_model=JobStatus)
    async def ingest_status(job_id: str) -> JobStatus:
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="unknown job id")
        return jobs[job_id]

    @app.post("/evaluate")
    async def evaluate(request: EvaluateRequest) -> dict[str, object]:
        try:
            dataset = GoldenDataset.load(request.dataset)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        runner = EvaluationRunner(settings, top_k=request.top_k)
        report = await asyncio.to_thread(
            runner.evaluate, dataset, request.corpus_dir, mode=request.mode
        )
        return report.model_dump(mode="json")

    @app.get("/documents")
    async def documents() -> list[dict[str, object]]:
        return [
            {
                "id": document.id,
                "source_uri": document.source_uri,
                "title": document.title,
                "version": document.version,
                "content_hash": document.content_hash,
                "chunks": sum(
                    1
                    for chunk in pipeline.store.chunks.values()
                    if chunk.document_id == document.id
                ),
            }
            for document in pipeline.store.documents.values()
        ]

    return app


app = create_app()
