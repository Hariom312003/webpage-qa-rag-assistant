PAGE_URL = "https://example.com/article"
PAGE_CONTENT = (
    "Photosynthesis is the process by which green plants and some other organisms "
    "use sunlight to synthesize nutrients from carbon dioxide and water. "
    "Photosynthesis in plants generally involves the green pigment chlorophyll and "
    "generates oxygen as a byproduct. It occurs primarily in the leaves of plants, "
    "within a specialized organelle called the chloroplast."
)


def test_summarizing_unscanned_page_returns_404(client):
    response = client.post("/api/v1/summarize", json={"url": PAGE_URL})
    assert response.status_code == 404
    assert response.json()["error"] == "page_not_scanned"


def test_summarize_returns_parsed_tldr_and_key_points(client, fake_gemini):
    scan = client.post(
        "/api/v1/scan",
        json={"url": PAGE_URL, "title": "Photosynthesis", "content": PAGE_CONTENT},
    )
    fake_gemini.next_summary = (
        "Plants convert sunlight into energy.\n\n- Uses chlorophyll\n- Produces oxygen"
    )

    response = client.post("/api/v1/summarize", json={"url": PAGE_URL})

    assert response.status_code == 200
    body = response.json()
    assert body["summary"] == "Plants convert sunlight into energy."
    assert body["key_points"] == ["Uses chlorophyll", "Produces oxygen"]
    assert body["chunks_used"] == scan.json()["chunks_indexed"]
    assert fake_gemini.calls[0]["kind"] == "summary"


def test_clear_page_then_summarize_returns_404_again(client, fake_gemini):
    client.post(
        "/api/v1/scan",
        json={"url": PAGE_URL, "title": "Photosynthesis", "content": PAGE_CONTENT},
    )
    clear_response = client.request("DELETE", "/api/v1/pages", params={"url": PAGE_URL})
    assert clear_response.status_code == 200
    assert clear_response.json()["status"] == "cleared"

    response = client.post("/api/v1/summarize", json={"url": PAGE_URL})
    assert response.status_code == 404


def test_clearing_a_never_scanned_page_is_not_an_error(client):
    response = client.request(
        "DELETE", "/api/v1/pages", params={"url": "https://example.com/never-scanned"}
    )
    assert response.status_code == 200
    assert response.json()["status"] == "cleared"
