"""
Gemini API client wrapper.

Uses the official `google-genai` SDK — the unified SDK Google now
documents for the Gemini Developer API (`from google import genai`),
replacing the older, now-deprecated `google-generativeai` package that
a lot of existing tutorials still reference.

Beyond a thin SDK call, this wrapper:

  1. Fails fast with a clear, actionable error if no API key is
     configured, instead of a confusing SDK-level auth error surfacing
     deep inside a request.
  2. Enforces a hard wall-clock timeout via a dedicated thread pool,
     regardless of whichever timeout behavior the installed SDK version
     implements internally — a defensive measure given how fast these
     SDKs change (see the version churn this project's own research
     turned up between Feb-June 2026).
  3. Classifies whatever the SDK raises onto our own exception hierarchy
     (InvalidApiKeyError / GeminiRateLimitError / GeminiTimeoutError /
     GeminiUnavailableError), so the rest of the app never needs to know
     which SDK it's calling or how that SDK's exceptions are shaped.
  4. Retries transient failures (rate limit, momentary unavailability)
     with exponential backoff; never retries an auth error, since
     retrying a bad key three times just burns the timeout budget for
     no benefit.
"""

from __future__ import annotations

import concurrent.futures
import logging
import time
from typing import Any

from app.core.errors import (
    GeminiRateLimitError,
    GeminiTimeoutError,
    GeminiUnavailableError,
    InvalidApiKeyError,
)

logger = logging.getLogger(__name__)

_AUTH_MARKERS = (
    "401",
    "403",
    "api_key_invalid",
    "permission_denied",
    "api key not valid",
)
_RATE_LIMIT_MARKERS = ("429", "resource_exhausted", "rate limit", "quota")
_TIMEOUT_MARKERS = ("504", "deadline_exceeded", "timed out", "timeout")


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._client: Any = None
        # A small dedicated pool purely to give blocking SDK calls a hard
        # wall-clock deadline. Not a general-purpose concurrency pool.
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="gemini-call"
        )

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _client_or_raise(self) -> Any:
        if not self._api_key:
            raise InvalidApiKeyError(
                "GEMINI_API_KEY is not set. Get a free key at https://aistudio.google.com/apikey "
                "and add it to backend/.env, then restart the server."
            )
        if self._client is None:
            from google import (
                genai,
            )  # lazy import — keeps module import cheap without the package installed

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def generate_answer(self, prompt: str, system_instruction: str) -> str:
        return self._generate(
            prompt, system_instruction, max_output_tokens=1024, temperature=0.2
        )

    def generate_summary(self, prompt: str, system_instruction: str) -> str:
        return self._generate(
            prompt, system_instruction, max_output_tokens=1536, temperature=0.3
        )

    def _generate(
        self,
        prompt: str,
        system_instruction: str,
        *,
        max_output_tokens: int,
        temperature: float,
    ) -> str:
        from google.genai import types  # lazy import

        client = self._client_or_raise()
        safety_settings = [
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                threshold=types.HarmBlockThreshold.BLOCK_NONE,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                threshold=types.HarmBlockThreshold.BLOCK_NONE,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                threshold=types.HarmBlockThreshold.BLOCK_NONE,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=types.HarmBlockThreshold.BLOCK_NONE,
            ),
        ]
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            safety_settings=safety_settings,
        )

        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            future = self._executor.submit(
                client.models.generate_content,
                model=self._model,
                contents=prompt,
                config=config,
            )
            try:
                response = future.result(timeout=self._timeout)
                text = getattr(response, "text", None)
                if not text:
                    raise GeminiUnavailableError("Gemini returned an empty response.")
                logger.info("RAW GEMINI RESPONSE (len=%d):\n%s", len(text), text)
                return text.strip()
            except concurrent.futures.TimeoutError:
                # The background call may still be running (Python
                # threads can't be forcibly killed) — we just stop
                # waiting on it and surface a timeout to the caller.
                last_error = GeminiTimeoutError(
                    f"Gemini did not respond within {self._timeout:.0f}s."
                )
                logger.warning(
                    "Gemini call timed out (attempt %d/%d)",
                    attempt + 1,
                    self._max_retries + 1,
                )
            except InvalidApiKeyError:
                raise
            except Exception as exc:  # noqa: BLE001 - intentionally broad; classified below
                mapped = self._classify(exc)
                if isinstance(mapped, InvalidApiKeyError):
                    raise mapped from exc  # never worth retrying
                last_error = mapped
                logger.warning(
                    "Gemini call failed (%s: %s), attempt %d/%d",
                    type(exc).__name__,
                    exc,
                    attempt + 1,
                    self._max_retries + 1,
                )

            if attempt < self._max_retries:
                time.sleep(2**attempt)  # 1s, 2s, 4s, ...

        assert last_error is not None
        raise last_error

    @staticmethod
    def _classify(exc: Exception) -> Exception:
        text = f"{type(exc).__name__} {exc}".lower()
        if any(marker in text for marker in _AUTH_MARKERS):
            return InvalidApiKeyError(
                "Gemini rejected the API key. Double-check GEMINI_API_KEY in backend/.env."
            )
        if any(marker in text for marker in _RATE_LIMIT_MARKERS):
            return GeminiRateLimitError(
                "Gemini API rate limit reached. Wait a moment and try again, or check your quota "
                "at https://aistudio.google.com."
            )
        if any(marker in text for marker in _TIMEOUT_MARKERS):
            return GeminiTimeoutError("Gemini API timed out.")
        return GeminiUnavailableError(f"Gemini API is currently unavailable ({exc}).")
