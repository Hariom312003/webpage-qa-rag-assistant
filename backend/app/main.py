"""
Application entry point.

Run with:
    uvicorn app.main:app --host 127.0.0.1 --port 8000
or:
    python -m app.main

Deliberately run with a single worker (the default). Embedding model,
vector store, and Gemini client are all initialized once at startup and
held as in-process singletons on `app.state` — multiple worker processes
would each load their own copy of the embedding model (wasteful) and each
open their own SQLite-backed Chroma connection against the same file
(Chroma's persistent backend serializes writes per-process, so concurrent
workers writing to the same path can collide). For horizontal scaling
beyond a single-user local tool, switch VectorStoreService to Chroma's
HttpClient against one shared Chroma server — see README "Future
Improvements".
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import get_settings
from app.core.errors import register_exception_handlers
from app.logging_config import configure_logging
from app.services.embeddings import EmbeddingService
from app.services.gemini_client import GeminiClient
from app.services.rag_pipeline import RAGService
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level, settings.gemini_api_key)
    logger.info(
        "Starting up \u2014 initializing embedding model, vector store, and Gemini client"
    )

    if not settings.gemini_api_key:
        logger.warning(
            "GEMINI_API_KEY is not set. The server will start, but /ask and /summarize will fail "
            "until a key is added to backend/.env and the server is restarted. Get a free key at "
            "https://aistudio.google.com/apikey"
        )

    embedding_service = EmbeddingService(
        model_name=settings.embedding_model,
        fallback_model_name=settings.embedding_fallback_model,
        hf_token=settings.hf_token,
        batch_size=settings.embedding_batch_size,
    )
    vector_store = VectorStoreService(
        db_path=settings.chroma_db_path,
        collection_name=settings.collection_name_for(embedding_service.active_model_name),
    )
    gemini_client = GeminiClient(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        timeout_seconds=settings.gemini_timeout_seconds,
        max_retries=settings.gemini_max_retries,
    )
    rag_service = RAGService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        gemini_client=gemini_client,
        chunk_size=settings.chunk_size_chars,
        chunk_overlap=settings.chunk_overlap_chars,
        top_k=settings.top_k,
        similarity_distance_threshold=settings.distance_threshold_for(
            embedding_service.active_model_name
        ),
        min_content_chars=settings.min_content_chars,
        max_page_chars=settings.max_page_chars,
        summary_context_char_budget=settings.summary_context_char_budget,
    )

    app.state.rag_service = rag_service
    logger.info(
        "Startup complete \u2014 embedding model in use: %s | Gemini model: %s | Gemini configured: %s",
        embedding_service.active_model_name,
        settings.gemini_model,
        gemini_client.is_configured,
    )

    yield

    logger.info("Shutting down")
    gemini_client.close()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Webpage Q&A RAG API",
        description="Retrieval-Augmented Generation backend for the Webpage Q&A Chrome extension.",
        version="1.0.0",
        lifespan=lifespan,
    )

    # Chrome extension popups/service workers have an origin like
    # chrome-extension://<random-id-per-install>. A regex scoped to that
    # scheme is meaningfully tighter than allow_origins=["*"] (which
    # would accept requests from any website on the internet) while not
    # requiring us to hardcode one specific extension ID, which would
    # break for every other developer who loads this extension unpacked.
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=settings.cors_origin_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)
    app.include_router(router)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=True)
