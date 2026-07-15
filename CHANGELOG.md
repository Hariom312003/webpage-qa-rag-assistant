# Changelog

## [1.1.0] — 2026-07-16 — Hybrid Search & Stability Enhancements

This release improves the precision of the RAG retrieval pipeline and resolves API safety-related truncations and daily free-tier rate limits.

### Added
- **Hybrid Search (Lexical + Semantic)**: Created a pure-Python, in-memory BM25 indexer [`bm25.py`](file:///d:/my%20project/Webpage-QA-RAG-Gemini-Production/webpage-qa-rag/backend/app/services/bm25.py) to score query relevance on alphanumeric/technical words. Integrated dense vector queries and sparse lexical scores using Reciprocal Rank Fusion (RRF, $k=60$).
- **Permissive Safety Configurations**: Configured safety settings (`types.HarmBlockThreshold.BLOCK_NONE` for HATE_SPEECH, HARASSMENT, SEXUALLY_EXPLICIT, and DANGEROUS_CONTENT) to bypass default Gemini content blocks that cut off biographical page generations.
- **Automated Tests**: Added [`test_bm25.py`](file:///d:/my%20project/Webpage-QA-RAG-Gemini-Production/webpage-qa-rag/backend/tests/test_bm25.py) and hybrid integration tests in [`test_api_ask.py`](file:///d:/my%20project/Webpage-QA-RAG-Gemini-Production/webpage-qa-rag/backend/tests/test_api_ask.py#L99-L121) bringing the test count to 61 passing tests.

### Changed
- **Default LLM Model**: Switched from `gemini-3.5-flash` (capped at 20 requests/day on the free tier) to **`gemini-3.1-flash-lite`** (allowing 1,500 requests/day and 15 requests/minute).
- **Summary Verbosity**: Updated prompt parameters to generate deep, multi-paragraph summaries of at least 200–300 words alongside key highlights.
- **Grounded Gate Threshold**: Configured the pipeline to proceed with Gemini if *either* vector distance passes the threshold *or* BM25 matches at least one query token (BM25 score > 0).

---

## [1.0.0] — Initial production-grade implementation

No prior codebase was provided alongside the project specification (see README "A note on how this repo came to be"), so this release is a ground-up build against that specification rather than a diff against existing code.

### Added
- **Backend**: modular FastAPI application (`config` / `logging` / `api` / `core` / `models` / `services` / `utils` separated per the spec's architecture requirement), with a hand-rolled RAG pipeline (no LangChain — see README "Key engineering decisions").
- **LLM integration**: Google Gemini via the official `google-genai` SDK, replacing Ollama entirely. Configurable model, timeout, and retry count; automatic classification of Gemini errors into rate-limit / auth / timeout / unavailable, each mapped to the correct HTTP status.
- **Embeddings**: local, free, `google/embeddinggemma-300m` with automatic fallback to `sentence-transformers/all-MiniLM-L6-v2` if the gated model isn't accessible.
- **Vector store**: ChromaDB `PersistentClient`, cosine similarity space, explicit embeddings only, per-URL metadata filtering.
- **RAG behavior**: paragraph-aware chunking with overlap, content-hash-based scan caching, similarity-threshold short-circuit to avoid hallucination *and* unnecessary LLM calls, whole-document (sampled, capped) summarization, keyword-based summary-intent routing from the free-text ask box.
- **Chrome extension**: Manifest V3, `activeTab` + `scripting` (no standing content script, no broad host permissions), popup UI with scan/ask/summarize flows, expandable source citations with similarity scores, an options page for backend URL configuration, session-scoped per-page state and conversation history.
- **Error handling**: a full custom exception hierarchy mapped to specific HTTP statuses; a catch-all handler that never leaks internals to the client; graceful degradation when Gemini isn't configured or the embedding model isn't accessible.
- **Tests**: 57 tests across chunking, text cleaning, prompt construction, the full API surface, and error classification — see README "Testing" for what's faked and why.
- **Docs**: this README, inline docstrings throughout explaining the reasoning behind non-obvious decisions, `.env.example` with every setting documented, Dockerfile + docker-compose for containerized deployment.
