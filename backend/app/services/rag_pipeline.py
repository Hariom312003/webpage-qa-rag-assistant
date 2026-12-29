"""
RAG orchestration — the one module that knows the full pipeline shape:

    ingest_page:      clean -> hash/dedupe -> chunk -> embed -> upsert
    answer_question:  embed query -> similarity search -> threshold gate
                       -> prompt -> Gemini -> parse
    summarize_page:   fetch all chunks -> sample-to-budget -> prompt
                       -> Gemini -> parse

API routes stay thin (parse HTTP in, call one of these three methods,
return the result) — everything that is actually "the RAG system" lives
here, so it can be unit-tested without an HTTP server in the loop.
"""

from __future__ import annotations

import logging
import re
import time

from app.core.errors import EmptyPageContentError, PageNotScannedError
from app.models.schemas import AskResponse, ScanResponse, SourceChunk, SummarizeResponse
from app.services.chunking import chunk_text, select_context_for_summary
from app.services.embeddings import EmbeddingService
from app.services.gemini_client import GeminiClient
from app.services.bm25 import SimpleBM25
from app.services.prompt_builder import (
    FALLBACK_ANSWER,
    QA_SYSTEM_INSTRUCTION,
    SUMMARY_SYSTEM_INSTRUCTION,
    build_qa_prompt,
    build_summary_prompt,
    parse_summary_response,
)
from app.services.vector_store import VectorStoreService, RetrievedChunk
from app.utils.text_cleaning import clean_text, content_hash

logger = logging.getLogger(__name__)

# Deliberately a regex heuristic, not an LLM call: classifying "is this a
# summary request" with the LLM itself would cost an extra round trip
# and quota on every single question just to route it. This covers the
# phrasings the spec calls out explicitly (summarize / summary / tldr /
# main points) plus a couple of natural variants, and errs toward the
# dedicated /summarize endpoint for anything it doesn't recognize —
# false negatives just mean a normal grounded-QA answer, which is a
# gentle failure mode, not a broken one.
_SUMMARY_INTENT_PATTERN = re.compile(
    r"\b(summar\w*|tl;?dr|main\s+points?|key\s+points?|overview|explain\s+this\s+page|what\s+is\s+this\s+(page|article|website|about)\s+about|what\s+is\s+this\s+about)\b",
    re.IGNORECASE,
)


def is_summary_request(question: str) -> bool:
    return bool(_SUMMARY_INTENT_PATTERN.search(question))


class RAGService:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStoreService,
        gemini_client: GeminiClient,
        chunk_size: int,
        chunk_overlap: int,
        top_k: int,
        similarity_distance_threshold: float,
        min_content_chars: int,
        max_page_chars: int,
        summary_context_char_budget: int,
    ) -> None:
        self._embeddings = embedding_service
        self._store = vector_store
        self._gemini = gemini_client
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._top_k = top_k
        self._distance_threshold = similarity_distance_threshold
        self._min_content_chars = min_content_chars
        self._max_page_chars = max_page_chars
        self._summary_budget = summary_context_char_budget

    @property
    def gemini_configured(self) -> bool:
        """Exposed for the /health endpoint, so it doesn't need to reach
        into GeminiClient's internals directly."""
        return self._gemini.is_configured

    @property
    def embedding_model_in_use(self) -> str:
        """Exposed for the /health endpoint — reports whichever model
        actually loaded, which may be the fallback if the primary
        (gated) model wasn't accessible."""
        return self._embeddings.active_model_name

    @property
    def embedding_available(self) -> bool:
        """False if both the primary and fallback embedding models
        failed to load (e.g. no network at all). /scan, /ask, and
        /summarize will raise EmbeddingModelError until this is true."""
        return self._embeddings.is_available

    def ingest_page(self, url: str, title: str, raw_content: str) -> ScanResponse:
        cleaned = clean_text(raw_content)
        if len(cleaned) < self._min_content_chars:
            raise EmptyPageContentError(
                f"Page content is too short to index ({len(cleaned)} characters after cleaning; "
                f"minimum is {self._min_content_chars}). This usually means the page hadn't finished "
                "loading yet, or is mostly images/video with little extractable text."
            )

        truncated = len(cleaned) > self._max_page_chars
        if truncated:
            cleaned = cleaned[: self._max_page_chars]
            logger.info(
                "Page content truncated to %d chars (url=%s)", self._max_page_chars, url
            )

        new_hash = content_hash(cleaned)
        existing = self._store.get_page_metadata(url)
        if existing is not None and existing.get("content_hash") == new_hash:
            logger.info(
                "Scan cache hit for %s — content unchanged, skipping re-embedding", url
            )
            return ScanResponse(
                status="cached",
                url=url,
                chunks_indexed=self._store.count_for_url(url),
                truncated=truncated,
            )

        if existing is not None:
            logger.info("Content changed for %s since last scan — re-indexing", url)
            self._store.delete_page(url)

        chunks = chunk_text(cleaned, self._chunk_size, self._chunk_overlap)
        start = time.perf_counter()
        embeddings = self._embeddings.embed_documents(chunks)
        elapsed = time.perf_counter() - start
        logger.info(
            "Embedded %d chunks for %s in %.2fs (model=%s)",
            len(chunks),
            url,
            elapsed,
            self._embeddings.active_model_name,
        )
        self._store.upsert_chunks(
            url, title, chunks, embeddings, new_hash, scanned_at=time.time()
        )
        return ScanResponse(
            status="indexed", url=url, chunks_indexed=len(chunks), truncated=truncated
        )

    def answer_question(self, url: str, question: str) -> AskResponse:
        if not self._store.has_page(url):
            raise PageNotScannedError(
                "This page hasn't been scanned yet. Click 'Scan Page' first, then ask your question."
            )

        if is_summary_request(question):
            summary = self.summarize_page(url)
            return AskResponse(
                answer=summary.summary,
                grounded=True,
                sources=[],
                mode="summary",
                key_points=summary.key_points,
            )

        # Retrieve all chunks for lexical indexing and complete ranking
        all_chunks = self._store.get_all_retrieved_chunks(url)
        if not all_chunks:
            return AskResponse(
                answer=FALLBACK_ANSWER, grounded=False, sources=[], mode="answer"
            )

        # 1. Sparse Search: BM25
        corpus = [c.text for c in all_chunks]
        bm25 = SimpleBM25(corpus)
        bm25_scores = bm25.get_scores(question)
        
        # Sort chunks by BM25 score descending to assign BM25 ranks
        bm25_sorted_chunks = sorted(
            zip(all_chunks, bm25_scores),
            key=lambda item: item[1],
            reverse=True
        )
        
        # 2. Dense Search: Vector Search
        query_embedding = self._embeddings.embed_queries([question])[0]
        # Query for all chunks to get complete semantic distances for RRF ranking
        vector_results = self._store.query(url, query_embedding, len(all_chunks))
        
        # Map retrieved chunks to their vector info
        vector_chunk_map = {vr.chunk_index: vr for vr in vector_results}

        # 3. Reciprocal Rank Fusion (RRF)
        # Using constant k=60 to balance high and low ranks
        rrf_scores = {}
        
        # Add vector rank scores
        for rank, vr in enumerate(vector_results):
            rrf_scores[vr.chunk_index] = rrf_scores.get(vr.chunk_index, 0.0) + 1.0 / (60.0 + rank + 1)
            
        # Add BM25 rank scores
        for rank, (chunk, score) in enumerate(bm25_sorted_chunks):
            rrf_scores[chunk.chunk_index] = rrf_scores.get(chunk.chunk_index, 0.0) + 1.0 / (60.0 + rank + 1)

        # Sort all chunks by their final RRF scores descending
        fused_chunks = sorted(
            all_chunks,
            key=lambda c: rrf_scores.get(c.chunk_index, 0.0),
            reverse=True
        )

        # 4. Unified Threshold Gate
        best_vector_distance = vector_results[0].distance if vector_results else 2.0
        best_bm25_score = max(bm25_scores) if bm25_scores else 0.0
        
        vector_passed = best_vector_distance <= self._distance_threshold
        bm25_passed = best_bm25_score > 0.0

        if not (vector_passed or bm25_passed):
            logger.info(
                "No relevant chunks matched vector threshold (best_distance=%s, threshold=%s) "
                "and no keywords matched (best_bm25_score=%s) — skipping Gemini call",
                round(best_vector_distance, 4) if vector_results else None,
                self._distance_threshold,
                round(best_bm25_score, 4)
            )
            return AskResponse(
                answer=FALLBACK_ANSWER, grounded=False, sources=[], mode="answer"
            )

        # Select top k chunks based on fused ranks
        top_fused = fused_chunks[:self._top_k]
        
        # Build list of RetrievedChunk with accurate distance values for display
        final_results = []
        for c in top_fused:
            vec_info = vector_chunk_map.get(c.chunk_index)
            distance = vec_info.distance if vec_info else 1.0
            final_results.append(
                RetrievedChunk(
                    text=c.text,
                    chunk_index=c.chunk_index,
                    distance=distance
                )
            )

        prompt = build_qa_prompt(question, final_results)
        answer_text = self._gemini.generate_answer(prompt, QA_SYSTEM_INSTRUCTION)
        if answer_text.strip().rstrip(".").lower() == FALLBACK_ANSWER.rstrip(".").lower():
            # The model found nothing, so there are no sources to show for it.
            return AskResponse(
                answer=FALLBACK_ANSWER, grounded=False, sources=[], mode="answer"
            )
        
        sources = [
            SourceChunk(
                chunk_index=r.chunk_index,
                text_snippet=_snippet(r.text),
                similarity=round(1 - r.distance, 4),
            )
            for r in final_results
        ]
        return AskResponse(
            answer=answer_text, grounded=True, sources=sources, mode="answer"
        )

    def clear_page(self, url: str) -> None:
        """Delete a page's indexed chunks. Idempotent by design (DELETE
        semantics) — clearing a page that was never scanned is not an
        error, it's just already in the desired end state."""
        self._store.delete_page(url)
        logger.info("Cleared indexed data for %s", url)

    def summarize_page(self, url: str) -> SummarizeResponse:
        metadata = self._store.get_page_metadata(url)
        if metadata is None:
            raise PageNotScannedError(
                "This page hasn't been scanned yet. Click 'Scan Page' first, then request a summary."
            )
        all_chunks = self._store.get_all_chunks_ordered(url)
        context_text = select_context_for_summary(all_chunks, self._summary_budget)
        prompt = build_summary_prompt(metadata.get("title", ""), context_text)
        raw = self._gemini.generate_summary(prompt, SUMMARY_SYSTEM_INSTRUCTION)
        summary, key_points = parse_summary_response(raw)
        return SummarizeResponse(
            summary=summary, key_points=key_points, chunks_used=len(all_chunks)
        )


def _snippet(text: str, max_len: int = 200) -> str:
    text = text.strip().replace("\n", " ")
    return text if len(text) <= max_len else text[: max_len - 1].rstrip() + "\u2026"
