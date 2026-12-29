"""
Centralized application configuration.

Every tunable in this project (model names, chunking parameters, retrieval
thresholds, server limits) lives here and nowhere else. Nothing is
hardcoded inline in services or routes — if you need to change behavior,
change it in `.env`, not in code.

Settings are loaded via pydantic-settings, which:
  1. Reads values from a `.env` file (if present) in the working directory.
  2. Falls back to real environment variables (useful in Docker/CI).
  3. Falls back to the defaults below.
  4. Validates types and raises a clear error on startup if something is
     malformed, instead of failing confusingly deep inside a request.
"""

import re
from functools import lru_cache
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------------------------------------------------------------- #
    # Gemini API
    # ---------------------------------------------------------------- #
    # Left blank by default on purpose: the app must start even without a
    # key (so the extension/frontend can be developed independently), but
    # every Gemini-backed endpoint will fail fast with a clear error until
    # one is provided. Never commit a real key — this is read from `.env`,
    # which is gitignored.
    gemini_api_key: str = Field(default="", description="Google AI Studio API key")

    # gemini-2.5-flash is the safe default: confirmed stable (non-preview),
    # confirmed free-tier, confirmed real model ID at time of writing.
    # Google's newer "Gemini 3 Flash" is now positioned as the recommended
    # free-tier model, but only preview-suffixed IDs (e.g.
    # "gemini-3-flash-preview") could be confirmed against official docs
    # at build time — preview IDs can be renamed or retired without
    # notice, which is too risky for a hardcoded default. Swap this one
    # value to try a newer model; nothing else in the codebase needs to
    # change. Current model list: https://ai.google.dev/gemini-api/docs/models
    gemini_model: str = Field(default="gemini-3.1-flash-lite")

    gemini_timeout_seconds: float = Field(default=15.0, gt=0)
    gemini_max_retries: int = Field(default=1, ge=0, le=5)

    # ---------------------------------------------------------------- #
    # Embeddings (local, via sentence-transformers — no network calls
    # per-request, no per-token cost, keeps page content off any
    # third-party embedding API).
    # ---------------------------------------------------------------- #
    # google/embeddinggemma-300m is a gated model on Hugging Face: a free
    # HF account + accepting Google's license + an HF token are required.
    # See README "Getting a Hugging Face token" for the two-minute setup.
    # If loading fails for any reason (no token, offline, license not
    # accepted), EmbeddingService automatically falls back to the
    # ungated `embedding_fallback_model` below and logs a warning — the
    # app still works, just with a slightly less accurate model.
    embedding_model: str = Field(default="google/embeddinggemma-300m")
    embedding_fallback_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_batch_size: int = Field(default=32, gt=0)
    hf_token: str = Field(
        default="", description="Hugging Face token, only needed for gated models"
    )

    # ---------------------------------------------------------------- #
    # Vector store
    # ---------------------------------------------------------------- #
    chroma_db_path: str = Field(default="./data/chroma")
    chroma_collection_name: str = Field(default="webpages")

    # ---------------------------------------------------------------- #
    # Chunking (character-based, not token-based — see chunking.py for
    # why that trade-off is fine for this use case)
    # ---------------------------------------------------------------- #
    chunk_size_chars: int = Field(default=800, gt=0)
    chunk_overlap_chars: int = Field(default=120, ge=0)

    # ---------------------------------------------------------------- #
    # Retrieval / RAG behavior
    # ---------------------------------------------------------------- #
    top_k: int = Field(default=5, gt=0, le=20)
    # Cosine distance threshold (0 = identical, 2 = opposite). Above this,
    # we treat the page as having no relevant content and skip the LLM
    # call entirely rather than risk a hallucinated answer AND save an
    # API call. This is a heuristic, not a guarantee — the prompt's
    # grounding instruction is the primary anti-hallucination defense.
    similarity_distance_threshold: float = Field(default=0.65, ge=0.0, le=2.0)
    # Distances from different embedding models are not comparable. With the
    # MiniLM fallback, answerable questions were measured up to 1.06 and
    # unrelated ones from 0.89, so no cut-off separates them: the default of
    # 2.0 (the maximum) sends every question to the model, which replies
    # "Not mentioned in the page." when the page does not cover it.
    similarity_distance_threshold_fallback: float = Field(default=2.0, ge=0.0, le=2.0)

    # ---------------------------------------------------------------- #
    # Page content limits
    # ---------------------------------------------------------------- #
    min_content_chars: int = Field(default=50, ge=0)
    max_page_chars: int = Field(default=200_000, gt=0)
    summary_context_char_budget: int = Field(default=60_000, gt=0)

    # ---------------------------------------------------------------- #
    # Server
    # ---------------------------------------------------------------- #
    host: str = Field(
        default="127.0.0.1"
    )  # localhost only by default — see README Security
    port: int = Field(default=8000)
    # Chrome extension origins look like chrome-extension://<random-id>.
    # A regex scoped to that scheme is meaningfully tighter than
    # allow_origins=["*"] (which would accept requests from any website)
    # while not requiring us to hardcode one specific extension ID.
    cors_origin_regex: str = Field(default=r"chrome-extension://.*")
    log_level: str = Field(default="INFO")

    def distance_threshold_for(self, model_name: str) -> float:
        if model_name == self.embedding_fallback_model:
            return self.similarity_distance_threshold_fallback
        return self.similarity_distance_threshold

    def collection_name_for(self, model_name: str) -> str:
        """One collection per embedding model: vector sizes differ, so
        switching models (for example after adding HF_TOKEN) must not reuse
        an index built by another one."""
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", model_name.split("/")[-1]).strip("-")
        return f"{self.chroma_collection_name}-{slug}"

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        v_upper = v.upper()
        if v_upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}, got {v!r}")
        return v_upper


@lru_cache
def get_settings() -> Settings:
    """
    Settings are cached (singleton) so the .env file is parsed once and
    every module shares the same validated instance.
    """
    return Settings()
