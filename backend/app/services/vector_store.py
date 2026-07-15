"""
ChromaDB wrapper.

Design choices worth calling out:

- We ALWAYS pass embeddings explicitly (never let Chroma compute them via
  its own embedding_function). This keeps EmbeddingService as the single
  source of truth for how text becomes vectors, and avoids Chroma silently
  downloading its own default model on first use.
- One collection, not one-per-URL. Every chunk is tagged with a `url`
  metadata field and every read is filtered with `where={"url": url}`.
  This avoids unbounded collection proliferation as more pages get
  scanned, at the cost of a metadata filter on every query — a good
  trade-off at "one user's browsing history" scale.
- `configuration={"hnsw": {"space": "cosine"}}` is the current Chroma
  config API. The older `metadata={"hnsw:space": "cosine"}` form still
  works but is being phased out in favor of this one.
- Telemetry is explicitly disabled. Aside from the privacy angle, this
  sandbox/CI environment has no route to Chroma's telemetry endpoint, so
  leaving it on just adds noisy failed connection attempts.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Mapping

import chromadb
from chromadb.config import Settings as ChromaSettings

logger = logging.getLogger(__name__)


def _safe_chunk_index(metadata: Mapping[str, Any], default: int) -> int:
    """Chroma's metadata values are typed as a broad union
    (str | int | float | bool | ...) since metadata is schemaless. We
    always write chunk_index as a real int in upsert_chunks, but read it
    back defensively rather than trusting that round-trip blindly."""
    value = metadata.get("chunk_index", default)
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    chunk_index: int
    distance: float


class VectorStoreService:
    def __init__(self, db_path: str, collection_name: str) -> None:
        self._client = chromadb.PersistentClient(
            path=db_path,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            configuration={"hnsw": {"space": "cosine"}},
        )

    def get_page_metadata(self, url: str) -> Mapping[str, Any] | None:
        result = self._collection.get(
            where={"url": url}, limit=1, include=["metadatas"]
        )
        metadatas = result.get("metadatas") or []
        return metadatas[0] if metadatas else None

    def has_page(self, url: str) -> bool:
        return self.get_page_metadata(url) is not None

    def count_for_url(self, url: str) -> int:
        result = self._collection.get(where={"url": url}, include=[])
        return len(result.get("ids") or [])

    def delete_page(self, url: str) -> None:
        self._collection.delete(where={"url": url})

    def upsert_chunks(
        self,
        url: str,
        title: str,
        chunks: list[str],
        embeddings: list[list[float]],
        content_hash: str,
        scanned_at: float,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must be the same length")
        if not chunks:
            return
        ids = [self._chunk_id(url, i) for i in range(len(chunks))]
        metadatas = [
            {
                "url": url,
                "title": title[:500],
                "chunk_index": i,
                "content_hash": content_hash,
                "scanned_at": scanned_at,
            }
            for i in range(len(chunks))
        ]
        # chromadb's type stubs expect numpy arrays for `embeddings` and a
        # narrower Mapping type for `metadatas` than what's actually
        # accepted at runtime — plain lists/dicts work correctly here
        # (exercised by the full test suite against a real
        # PersistentClient) without adding a direct numpy dependency
        # purely to satisfy the stub.
        self._collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,  # type: ignore[arg-type]
            metadatas=metadatas,  # type: ignore[arg-type]
        )

    def query(
        self, url: str, query_embedding: list[float], k: int
    ) -> list[RetrievedChunk]:
        results = self._collection.query(
            query_embeddings=[query_embedding],  # type: ignore[arg-type]
            n_results=k,
            where={"url": url},
            include=["documents", "metadatas", "distances"],
        )
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]
        return [
            RetrievedChunk(
                text=doc, chunk_index=_safe_chunk_index(meta, i), distance=dist
            )
            for i, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances))
        ]

    def get_all_chunks_ordered(self, url: str) -> list[str]:
        result = self._collection.get(
            where={"url": url}, include=["documents", "metadatas"]
        )
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        paired = sorted(
            zip(metadatas, documents),
            key=lambda pair: _safe_chunk_index(pair[0], 0),
        )
        return [doc for _, doc in paired]

    def get_all_retrieved_chunks(self, url: str) -> list[RetrievedChunk]:
        result = self._collection.get(
            where={"url": url}, include=["documents", "metadatas"]
        )
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        chunks = [
            RetrievedChunk(
                text=doc,
                chunk_index=_safe_chunk_index(meta, i),
                distance=1.0
            )
            for i, (doc, meta) in enumerate(zip(documents, metadatas))
        ]
        return sorted(chunks, key=lambda c: c.chunk_index)

    @staticmethod
    def _chunk_id(url: str, index: int) -> str:
        url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        return f"{url_hash}:{index}"
