"""
Request/response contracts for the API.

Keeping these separate from internal service dataclasses means the HTTP
contract can stay stable even if internal RAG data structures change —
and every field here has an explicit length/type constraint, so malformed
input is rejected by FastAPI's validation layer before it ever reaches
business logic (Phase 15: input validation).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, AnyHttpUrl


class ScanRequest(BaseModel):
    url: AnyHttpUrl
    title: str = Field(default="", max_length=500)
    content: str = Field(
        ..., max_length=1_000_000, description="Cleaned or raw extracted page text"
    )


class ScanResponse(BaseModel):
    status: Literal["indexed", "cached"]
    url: str
    chunks_indexed: int
    truncated: bool = False


class SourceChunk(BaseModel):
    chunk_index: int
    text_snippet: str
    similarity: float = Field(
        description="1 - cosine distance; higher is more relevant"
    )


class AskRequest(BaseModel):
    url: AnyHttpUrl
    question: str = Field(..., min_length=1, max_length=2000)


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    sources: list[SourceChunk] = Field(default_factory=list)
    mode: Literal["answer", "summary"] = "answer"
    key_points: list[str] = Field(default_factory=list)


class SummarizeRequest(BaseModel):
    url: AnyHttpUrl


class SummarizeResponse(BaseModel):
    summary: str
    key_points: list[str] = Field(default_factory=list)
    chunks_used: int


class ClearPageResponse(BaseModel):
    status: Literal["cleared"]
    url: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    gemini_configured: bool
    embedding_model_loaded: bool
    embedding_model_in_use: str
    vector_store_ready: bool


class ErrorResponse(BaseModel):
    error: str
    detail: str
