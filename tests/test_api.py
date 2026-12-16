from fastapi.testclient import TestClient

from hnrag.api import create_app
from hnrag.index import build_index


def test_api_endpoints(ingested):
    build_index(ingested)
    client = TestClient(create_app(ingested))
    health = client.get("/api/health").json()
    assert health["ok"] and health["generator"] == "extractive"
    assert client.get("/api/topics").json()["topics"]
    r = client.get("/api/search", params={"q": "learn rust", "k": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["sources"] and body["recommendations"]
    assert {"summary", "answer", "timings_ms"} <= body.keys()
    assert client.get("/api/search", params={"q": "x"}).status_code == 422
    assert client.get("/api/search", params={"q": "rust", "retriever": "nope"}).status_code == 422
    page = client.get("/")
    assert page.status_code == 200 and "HN Shelf" in page.text
    assert client.get("/static/app.js").status_code == 200


def test_api_without_index(settings):
    client = TestClient(create_app(settings))
    assert client.get("/api/health").json()["ok"] is False
    assert client.get("/api/search", params={"q": "rust"}).status_code == 503