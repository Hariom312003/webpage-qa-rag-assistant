PAGE_URL = "https://example.com/article"
PAGE_CONTENT = (
    "Photosynthesis is the process by which green plants and some other organisms "
    "use sunlight to synthesize nutrients from carbon dioxide and water. "
    "Photosynthesis in plants generally involves the green pigment chlorophyll and "
    "generates oxygen as a byproduct. It occurs primarily in the leaves of plants, "
    "within a specialized organelle called the chloroplast."
)


def test_scan_valid_page_indexes_successfully(client):
    response = client.post(
        "/api/v1/scan",
        json={"url": PAGE_URL, "title": "Photosynthesis", "content": PAGE_CONTENT},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "indexed"
    assert body["chunks_indexed"] > 0
    assert body["truncated"] is False


def test_scanning_identical_content_twice_hits_the_cache(client):
    first = client.post(
        "/api/v1/scan", json={"url": PAGE_URL, "title": "P", "content": PAGE_CONTENT}
    )
    second = client.post(
        "/api/v1/scan", json={"url": PAGE_URL, "title": "P", "content": PAGE_CONTENT}
    )
    assert first.json()["status"] == "indexed"
    assert second.json()["status"] == "cached"
    assert second.json()["chunks_indexed"] == first.json()["chunks_indexed"]


def test_scanning_changed_content_reindexes_instead_of_caching(client):
    client.post(
        "/api/v1/scan", json={"url": PAGE_URL, "title": "P", "content": PAGE_CONTENT}
    )
    updated_content = (
        PAGE_CONTENT + " A completely new paragraph was added to this page."
    )
    response = client.post(
        "/api/v1/scan", json={"url": PAGE_URL, "title": "P", "content": updated_content}
    )
    assert response.json()["status"] == "indexed"


def test_scanning_empty_content_returns_400(client):
    response = client.post(
        "/api/v1/scan", json={"url": PAGE_URL, "title": "Empty", "content": "   "}
    )
    assert response.status_code == 400
    assert response.json()["error"] == "empty_page_content"


def test_scanning_too_short_content_returns_400(client):
    response = client.post(
        "/api/v1/scan", json={"url": PAGE_URL, "title": "Tiny", "content": "hi"}
    )
    assert response.status_code == 400
    assert response.json()["error"] == "empty_page_content"


def test_scanning_invalid_url_returns_422(client):
    response = client.post(
        "/api/v1/scan",
        json={"url": "not-a-url", "title": "Bad", "content": PAGE_CONTENT},
    )
    assert response.status_code == 422


def test_scanning_missing_content_field_returns_422(client):
    response = client.post("/api/v1/scan", json={"url": PAGE_URL, "title": "Missing"})
    assert response.status_code == 422
