"""
API routes.

Handlers are deliberately plain `def`, not `async def`. Every one of
them does blocking, synchronous work under the hood — sentence-
transformers inference, a ChromaDB query, a Gemini SDK call. Under
`async def`, that blocking call would freeze the single asyncio event
loop for the *entire server* for its duration, stalling every other
concurrent request behind one slow embedding or one slow Gemini
response. FastAPI/Starlette automatically runs plain `def` route
handlers in a worker thread pool instead — the correct way to expose
blocking work through an async framework without manually threading
every call.

Routes themselves stay thin: parse the validated request, call exactly
one RAGService method, return its result. All actual RAG logic lives in
app/services/rag_pipeline.py, where it can be unit-tested directly.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_rag_service
from app.models.schemas import (
    AskRequest,
    AskResponse,
    ClearPageResponse,
    HealthResponse,
    ScanRequest,
    ScanResponse,
    SummarizeRequest,
    SummarizeResponse,
)
from app.services.rag_pipeline import RAGService

router = APIRouter(prefix="/api/v1")


@router.post(
    "/scan",
    response_model=ScanResponse,
    summary="Extract, chunk, embed, and index a webpage",
)
def scan_page(
    payload: ScanRequest, rag: RAGService = Depends(get_rag_service)
) -> ScanResponse:
    return rag.ingest_page(
        url=str(payload.url), title=payload.title, raw_content=payload.content
    )


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a grounded question about a previously scanned page",
)
def ask_question(
    payload: AskRequest, rag: RAGService = Depends(get_rag_service)
) -> AskResponse:
    return rag.answer_question(url=str(payload.url), question=payload.question)


@router.post(
    "/summarize",
    response_model=SummarizeResponse,
    summary="Summarize a previously scanned page",
)
def summarize_page_route(
    payload: SummarizeRequest, rag: RAGService = Depends(get_rag_service)
) -> SummarizeResponse:
    return rag.summarize_page(url=str(payload.url))


@router.delete(
    "/pages",
    response_model=ClearPageResponse,
    summary="Delete a previously scanned page's index",
)
def clear_page(
    url: str, rag: RAGService = Depends(get_rag_service)
) -> ClearPageResponse:
    rag.clear_page(url)
    return ClearPageResponse(status="cleared", url=url)


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Report backend and dependency status",
)
def health_check(rag: RAGService = Depends(get_rag_service)) -> HealthResponse:
    healthy = rag.gemini_configured and rag.embedding_available
    return HealthResponse(
        status="ok" if healthy else "degraded",
        gemini_configured=rag.gemini_configured,
        embedding_model_loaded=rag.embedding_available,
        embedding_model_in_use=rag.embedding_model_in_use,
        vector_store_ready=True,
    )
