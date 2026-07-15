"""
Local embedding service.

Model choice: google/embeddinggemma-300m (see README "Key Decisions" for
the full comparison against BGE/Qwen3/MiniLM). Embeddings run locally —
no per-call API cost, no network round trip per chunk, and page content
never leaves the machine except for the final Gemini generation call.

Three things make this class more than a thin SentenceTransformer wrapper:

1. Graceful fallback. embeddinggemma-300m is a *gated* HF model — it
   requires a free Hugging Face account, accepting Google's license on
   the model page, and (usually) an HF token. If that isn't set up yet,
   loading it raises an auth error. Rather than crash the whole backend
   over a missing token, we catch that, log an actionable warning, and
   fall back to the ungated `sentence-transformers/all-MiniLM-L6-v2` so
   the app stays usable end-to-end. See README "Troubleshooting".

2. Total-failure degradation, not a crash. If *both* the primary and the
   fallback fail to load — no internet at all, `sentence-transformers`
   not installed, or some other total failure — this service does NOT
   raise out of __init__ and take the whole FastAPI app down at startup.
   It logs the failure clearly and marks itself unavailable; only the
   endpoints that actually need embeddings (`/scan`, `/ask`,
   `/summarize`) then fail with a clean 503 (`EmbeddingModelError`),
   while `/health` keeps working and reports the degraded state. This is
   the same "handle no internet gracefully" requirement the spec calls
   out, applied to the one dependency most likely to have a real-world
   network hiccup on first run.

3. Query/document-aware encoding. embeddinggemma-300m was trained with
   different prompt templates for queries vs. documents, and using the
   wrong one measurably hurts retrieval quality. The sentence-transformers
   library exposes this via `model.encode_query()` / `encode_document()`
   convenience methods when a model defines them; for models that don't
   (e.g. the MiniLM fallback), those methods aren't required at all and
   we fall through to plain `.encode()`. Callers of this class never need
   to know which model is loaded — they always just call
   `embed_queries()` / `embed_documents()`.

The heavy `sentence_transformers` import happens lazily inside
`_try_load`, not at module import time. This keeps `import
app.services.embeddings` cheap and lets the test suite import this
module (and mock the class) without requiring torch/sentence-transformers
to be installed in the test environment.
"""

from __future__ import annotations

import logging
from typing import Any

from app.core.errors import EmbeddingModelError

logger = logging.getLogger(__name__)

UNAVAILABLE = "unavailable"


class EmbeddingService:
    def __init__(
        self,
        model_name: str,
        fallback_model_name: str,
        hf_token: str = "",
        batch_size: int = 32,
    ) -> None:
        self._batch_size = batch_size
        self._model, self._active_model_name = self._load_model(
            model_name, fallback_model_name, hf_token
        )

    @property
    def active_model_name(self) -> str:
        return self._active_model_name

    @property
    def is_available(self) -> bool:
        return self._model is not None

    @staticmethod
    def _try_load(model_name: str, kwargs: dict[str, Any]) -> Any:
        from sentence_transformers import SentenceTransformer  # lazy, heavy import

        logger.info("Loading embedding model %r ...", model_name)
        model = SentenceTransformer(model_name, **kwargs)
        logger.info("Loaded embedding model %r successfully.", model_name)
        return model

    def _load_model(
        self, model_name: str, fallback_model_name: str, hf_token: str
    ) -> tuple[Any, str]:
        kwargs: dict[str, Any] = {"token": hf_token} if hf_token else {}

        try:
            return self._try_load(model_name, kwargs), model_name
        except Exception as primary_exc:
            logger.warning(
                "Failed to load embedding model %r (%s: %s). Falling back to %r. "
                "If this is embeddinggemma-300m, it's a gated model — see README "
                "'Getting a Hugging Face token' to use the primary model.",
                model_name,
                type(primary_exc).__name__,
                primary_exc,
                fallback_model_name,
            )
            try:
                return self._try_load(fallback_model_name, {}), fallback_model_name
            except Exception as fallback_exc:
                logger.error(
                    "Both the primary embedding model (%r) and the fallback (%r) failed "
                    "to load (primary: %s; fallback: %s). /scan, /ask, and /summarize will "
                    "return 503 until this is resolved — check network access to Hugging "
                    "Face and that `sentence-transformers` is installed "
                    "(`pip install -r requirements.txt`).",
                    model_name,
                    fallback_model_name,
                    primary_exc,
                    fallback_exc,
                )
                return None, UNAVAILABLE

    @staticmethod
    def _encode(
        model: Any, texts: list[str], kind: str, batch_size: int
    ) -> list[list[float]]:
        method = getattr(model, f"encode_{kind}", None)
        if callable(method):
            vectors = method(texts, batch_size=batch_size, normalize_embeddings=True)
        else:
            try:
                vectors = model.encode(
                    texts,
                    prompt_name=kind,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                )
            except Exception:
                # Model has no "query"/"document" named prompt configured
                # (e.g. the MiniLM fallback) — plain encoding is correct.
                vectors = model.encode(
                    texts, batch_size=batch_size, normalize_embeddings=True
                )
        return vectors.tolist()

    def _require_model(self) -> Any:
        if self._model is None:
            raise EmbeddingModelError(
                "No embedding model is available (both the primary and fallback models "
                "failed to load — see the backend startup logs for why). Fix that and "
                "restart the server before scanning, asking, or summarizing."
            )
        return self._model

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._encode(self._require_model(), texts, "query", self._batch_size)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._encode(self._require_model(), texts, "document", self._batch_size)
