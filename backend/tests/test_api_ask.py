PAGE_URL = "https://example.com/article"
PAGE_CONTENT = (
    "Photosynthesis is the process by which green plants and some other organisms "
    "use sunlight to synthesize nutrients from carbon dioxide and water. "
    "Photosynthesis in plants generally involves the green pigment chlorophyll and "
    "generates oxygen as a byproduct. It occurs primarily in the leaves of plants, "
    "within a specialized organelle called the chloroplast."
)


def _scan(client):
    return client.post(
        "/api/v1/scan",
        json={"url": PAGE_URL, "title": "Photosynthesis", "content": PAGE_CONTENT},
    )


def test_asking_about_unscanned_page_returns_404(client):
    response = client.post(
        "/api/v1/ask", json={"url": PAGE_URL, "question": "What is this about?"}
    )
    assert response.status_code == 404
    assert response.json()["error"] == "page_not_scanned"


def test_relevant_question_returns_grounded_answer_and_calls_gemini(
    client, fake_gemini
):
    _scan(client)
    # Sharing the chunk's own vocabulary heavily guarantees the fake
    # hashed-bag-of-words embedding places this well within the
    # similarity threshold, deterministically exercising the "found a
    # relevant chunk" path rather than depending on estimating overlap.
    question = "Explain: green plants use sunlight to synthesize nutrients from carbon dioxide and water."
    response = client.post("/api/v1/ask", json={"url": PAGE_URL, "question": question})

    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is True
    assert body["answer"] == fake_gemini.next_answer
    assert len(body["sources"]) > 0
    assert len(fake_gemini.calls) == 1
    assert fake_gemini.calls[0]["kind"] == "answer"


def test_unrelated_question_short_circuits_without_calling_gemini(client, fake_gemini):
    _scan(client)
    # Deliberately disjoint vocabulary from PAGE_CONTENT.
    question = (
        "Rainy weather forecasts predict heavy showers across coastal cities tomorrow."
    )
    response = client.post("/api/v1/ask", json={"url": PAGE_URL, "question": question})

    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is False
    assert body["answer"] == "Not mentioned in the page."
    assert body["sources"] == []
    assert fake_gemini.calls == []  # Gemini must never have been called


def test_summary_style_question_routes_to_summary_and_still_returns_200(
    client, fake_gemini
):
    _scan(client)
    response = client.post(
        "/api/v1/ask", json={"url": PAGE_URL, "question": "Can you give me a tldr?"}
    )
    assert response.status_code == 200
    assert response.json()["mode"] == "summary"

    # Verify that general overview questions also route to summary
    response2 = client.post(
        "/api/v1/ask", json={"url": PAGE_URL, "question": "what is this page about?"}
    )
    assert response2.status_code == 200
    assert response2.json()["mode"] == "summary"
    
    assert len(fake_gemini.calls) == 2
    assert fake_gemini.calls[0]["kind"] == "summary"
    assert fake_gemini.calls[1]["kind"] == "summary"


def test_empty_question_returns_422(client):
    response = client.post("/api/v1/ask", json={"url": PAGE_URL, "question": ""})
    assert response.status_code == 422


def test_gemini_error_is_translated_to_the_matching_http_status(client, fake_gemini):
    from app.core.errors import GeminiRateLimitError

    _scan(client)
    fake_gemini.raise_error = GeminiRateLimitError("quota exceeded")
    question = "Explain: green plants use sunlight to synthesize nutrients from carbon dioxide and water."
    response = client.post("/api/v1/ask", json={"url": PAGE_URL, "question": question})
    assert response.status_code == 429
    assert response.json()["error"] == "gemini_rate_limited"


def test_hybrid_search_exact_match_low_similarity(client, fake_gemini):
    # Scan a custom page with specific technical keywords
    custom_url = "https://example.com/tech-article"
    custom_content = "This document defines specifications for part number AX-9081 and config hook useDeferredValue."
    client.post(
        "/api/v1/scan",
        json={"url": custom_url, "title": "Specs", "content": custom_content},
    )
    
    # Query with low semantic vector similarity (disjoint vocabulary) but exact technical key
    # Vector distance will be high, but BM25 will match "AX-9081"
    question = "Where is the documentation for AX-9081?"
    response = client.post("/api/v1/ask", json={"url": custom_url, "question": question})
    
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is True
    assert body["answer"] == fake_gemini.next_answer
    assert len(body["sources"]) > 0
    assert "AX-9081" in body["sources"][0]["text_snippet"]
    assert len(fake_gemini.calls) == 1


def test_a_not_found_reply_shows_no_sources(client, fake_gemini):
    _scan(client)
    fake_gemini.next_answer = "Not mentioned in the page"

    body = client.post(
        "/api/v1/ask",
        json={"url": PAGE_URL, "question": "What colour is the chloroplast?"},
    ).json()

    assert len(fake_gemini.calls) == 1
    assert body["answer"] == "Not mentioned in the page."
    assert body["grounded"] is False
    assert body["sources"] == []
