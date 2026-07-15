import pytest

from app.core.errors import (
    GeminiRateLimitError,
    GeminiTimeoutError,
    GeminiUnavailableError,
    InvalidApiKeyError,
)
from app.services.gemini_client import GeminiClient


@pytest.mark.parametrize(
    "raw_message,expected_type",
    [
        ("401 Unauthorized: API_KEY_INVALID", InvalidApiKeyError),
        ("PermissionDenied: 403 Missing or invalid API key", InvalidApiKeyError),
        (
            "429 RESOURCE_EXHAUSTED: quota exceeded for this project",
            GeminiRateLimitError,
        ),
        ("You have hit the rate limit, please slow down", GeminiRateLimitError),
        ("504 DEADLINE_EXCEEDED: the request timed out", GeminiTimeoutError),
        ("Connection reset by peer", GeminiUnavailableError),
        ("500 Internal Server Error", GeminiUnavailableError),
    ],
)
def test_classify_maps_common_gemini_errors_to_the_right_exception(
    raw_message, expected_type
):
    mapped = GeminiClient._classify(Exception(raw_message))
    assert isinstance(mapped, expected_type)


def test_gemini_client_without_api_key_fails_fast_with_actionable_message():
    client = GeminiClient(api_key="", model="gemini-2.5-flash")
    with pytest.raises(InvalidApiKeyError) as exc_info:
        client.generate_answer("some prompt", "some system instruction")
    assert "GEMINI_API_KEY" in str(exc_info.value)
    client.close()


def test_health_endpoint_reports_gemini_not_configured_when_key_missing(
    client, fake_gemini
):
    fake_gemini.is_configured = False
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["gemini_configured"] is False
    assert body["status"] == "degraded"
    assert body["embedding_model_in_use"] == "fake-embedding-model"


def test_health_endpoint_reports_ok_when_gemini_configured(client, fake_gemini):
    fake_gemini.is_configured = True
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_unexpected_exception_returns_generic_500_without_leaking_internals(
    app, rag_service, monkeypatch
):
    # TestClient re-raises server-side exceptions into the test process by
    # default (raise_server_exceptions=True) purely so a *bug* surfaces as
    # a real traceback during development. That default fights us here,
    # since we're deliberately testing that the catch-all handler already
    # turns this into a clean response for real clients — so this one
    # test builds its own client with that debug re-raise turned off.
    from fastapi.testclient import TestClient

    def _boom(*args, **kwargs):
        raise RuntimeError(
            "some unexpected internal detail that should not reach the client"
        )

    monkeypatch.setattr(rag_service, "ingest_page", _boom)
    local_client = TestClient(app, raise_server_exceptions=False)
    response = local_client.post(
        "/api/v1/scan",
        json={
            "url": "https://example.com/x",
            "title": "T",
            "content": "Enough content to pass validation here.",
        },
    )
    assert response.status_code == 500
    body = response.json()
    assert body["error"] == "internal_error"
    assert "some unexpected internal detail" not in body["detail"]
