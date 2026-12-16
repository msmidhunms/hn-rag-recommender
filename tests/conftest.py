"""Shared test fixtures.

Tests never touch the network. `synthetic_hn.json` is a small hand-written
fixture shaped like the HN Algolia API; it is NOT real Hacker News data.
"""

import json
from pathlib import Path

import pytest

from hnrag.config import get_settings

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_hn.json"


@pytest.fixture(scope="session")
def fixture_data() -> dict:
    return json.loads(FIXTURE.read_text())


@pytest.fixture()
def fake_fetch(fixture_data):
    def fetch(url: str, params: dict | None = None) -> dict:
        if url.endswith("/search"):
            return fixture_data["search"]
        item_id = url.rsplit("/", 1)[-1]
        return fixture_data["items"][item_id]

    return fetch


@pytest.fixture()
def settings(tmp_path):
    return get_settings(
        data_dir=tmp_path / "data",
        data_mode="sample",
        embedding_backend="tfidf",
        llm_provider="none",
        top_k=6,
    )


@pytest.fixture()
def ingested(settings, fake_fetch):
    from hnrag.ingest import run_ingest

    run_ingest(settings, fetch=fake_fetch, workers=1)
    return settings