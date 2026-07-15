"""
Application exceptions and their HTTP mapping.

Every error condition the RAG pipeline can hit is modeled as a specific
exception subclass here, and mapped to exactly one HTTP status code in
`register_exception_handlers`. Routes never construct HTTPException
directly and never leak raw stack traces to the client — the client
gets a stable {"error": ..., "detail": ..., "code": ...} JSON shape,
and the full traceback goes to the server log only.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base class for all application-level errors."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    code: str = "internal_error"

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


# --------------------------------------------------------------------- #
# Client-input errors (4xx) — the caller can fix these by changing the
# request.
# --------------------------------------------------------------------- #
class EmptyPageContentError(AppError):
    status_code = status.HTTP_400_BAD_REQUEST
    code = "empty_page_content"


class InvalidUrlError(AppError):
    status_code = status.HTTP_400_BAD_REQUEST
    code = "invalid_url"


class PageNotScannedError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    code = "page_not_scanned"


class QuestionTooLongError(AppError):
    status_code = status.HTTP_400_BAD_REQUEST
    code = "question_too_long"


# --------------------------------------------------------------------- #
# Upstream / dependency errors (5xx / 429 / 503 / 504) — the caller
# should retry later or fix their environment (e.g. API key).
# --------------------------------------------------------------------- #
class InvalidApiKeyError(AppError):
    status_code = status.HTTP_401_UNAUTHORIZED
    code = "invalid_gemini_api_key"


class GeminiRateLimitError(AppError):
    status_code = status.HTTP_429_TOO_MANY_REQUESTS
    code = "gemini_rate_limited"


class GeminiTimeoutError(AppError):
    status_code = status.HTTP_504_GATEWAY_TIMEOUT
    code = "gemini_timeout"


class GeminiUnavailableError(AppError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "gemini_unavailable"


class EmbeddingModelError(AppError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "embedding_model_unavailable"


class VectorStoreError(AppError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "vector_store_unavailable"


def register_exception_handlers(app: FastAPI) -> None:
    """Wire every AppError subclass (and anything unexpected) to a
    consistent JSON error response. Call once from main.py."""

    @app.exception_handler(AppError)
    async def _handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        # 5xx conditions are logged with a stack trace (operational
        # problem); 4xx conditions are logged briefly (caller mistake,
        # not a bug in our system) to avoid drowning real errors in
        # noise.
        if exc.status_code >= 500:
            logger.error(
                "%s on %s: %s", exc.code, request.url.path, exc.detail, exc_info=True
            )
        else:
            logger.info("%s on %s: %s", exc.code, request.url.path, exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.code, "detail": exc.detail},
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled exception on %s", request.url.path, exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_error",
                "detail": "Something went wrong on the server. Check the backend logs for details.",
            },
        )
