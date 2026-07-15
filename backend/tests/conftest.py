"""
Shared pytest fixtures.

Tests never touch the network or download a real model: FakeEmbeddingService
and FakeGeminiClient stand in for the two genuinely external dependencies
(a multi-hundred-MB downloaded model, a paid/rate-limited API). Everything
else — chunking, the real ChromaDB vector store, prompt construction,
FastAPI routing, error handling — runs for real, against a temp directory.

We deliberately never use `with TestClient(app) as client:` (which would
trigger the app's lifespan and attempt to load the real embedding model
and Gemini client). Instead the fake RAGService is injected directly via
`app.dependency_overrides`, and the plain (non-context-manager) TestClient
never sends an ASGI lifespan.startup event, so the real startup code
never runs in tests at all.
"""

from __future__ import annotations

import hashlib
import math
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_rag_service
from app.main import create_app
from app.services.rag_pipeline import RAGService
from app.services.vector_store import VectorStoreService


class FakeEmbeddingService:
    """A deterministic hashed-bag-of-words pseudo-embedding: each word is
    hashed into one of a fixed number of buckets and the resulting vector
    is L2-normalized. Unlike a hash of the whole string, this actually
    gives text sharing vocabulary a higher cosine similarity than text
    sharing none — which is what the retrieval/threshold logic needs in
    order to be meaningfully testable without a real ML model."""

    active_model_name = "fake-embedding-model"
    is_available = True
    _DIM = 64
    _WORD_RE = re.compile(r"[a-z0-9]+")

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self._DIM
        for word in self._WORD_RE.findall(text.lower()):
            bucket = (
                int(hashlib.sha256(word.encode("utf-8")).hexdigest(), 16) % self._DIM
            )
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]


class FakeGeminiClient:
    """Records every call it receives and returns a scripted response,
    so tests can assert both on output *and* on whether Gemini was
    called at all — e.g. to verify the low-similarity short-circuit
    never reaches the LLM."""

    def __init__(self, configured: bool = True) -> None:
        self.is_configured = configured
        self.calls: list[dict[str, Any]] = []
        self.next_answer = "This is a fake grounded answer."
        self.next_summary = "This page is about testing.\n\n- Point one\n- Point two"
        self.raise_error: Exception | None = None

    def generate_answer(self, prompt: str, system_instruction: str) -> str:
        self.calls.append(
            {
                "kind": "answer",
                "prompt": prompt,
                "system_instruction": system_instruction,
            }
        )
        if self.raise_error:
            raise self.raise_error
        return self.next_answer

    def generate_summary(self, prompt: str, system_instruction: str) -> str:
        self.calls.append(
            {
                "kind": "summary",
                "prompt": prompt,
                "system_instruction": system_instruction,
            }
        )
        if self.raise_error:
            raise self.raise_error
        return self.next_summary

    def close(self) -> None:
        pass


@pytest.fixture()
def temp_chroma_path(tmp_path: Path):
    path = tmp_path / "chroma"
    yield str(path)
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture()
def fake_gemini() -> FakeGeminiClient:
    return FakeGeminiClient()


@pytest.fixture()
def rag_service(temp_chroma_path: str, fake_gemini: FakeGeminiClient) -> RAGService:
    vector_store = VectorStoreService(
        db_path=temp_chroma_path, collection_name="test_pages"
    )
    return RAGService(
        embedding_service=FakeEmbeddingService(),
        vector_store=vector_store,
        gemini_client=fake_gemini,
        chunk_size=200,
        chunk_overlap=30,
        top_k=3,
        similarity_distance_threshold=0.65,
        min_content_chars=20,
        max_page_chars=50_000,
        summary_context_char_budget=5_000,
    )


@pytest.fixture()
def app(rag_service: RAGService):
    application = create_app()
    application.state.rag_service = rag_service
    application.dependency_overrides[get_rag_service] = lambda: rag_service
    return application


@pytest.fixture()
def client(app) -> TestClient:
    return TestClient(app)
