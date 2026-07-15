"""
FastAPI dependency providers.

The RAGService (and everything it wraps — embeddings, vector store,
Gemini client) is constructed exactly once, during the app's lifespan
startup, and stored on `app.state`. Routes obtain it through this
dependency instead of importing a module-level global — which is what
lets tests swap in a fake RAGService via `app.dependency_overrides`
without touching any route code.
"""

from __future__ import annotations

from fastapi import Request

from app.services.rag_pipeline import RAGService


def get_rag_service(request: Request) -> RAGService:
    return request.app.state.rag_service
