import pytest

from hnrag.index import build_index
from hnrag.retrieve import Retriever


@pytest.fixture()
def retriever(ingested):
    build_index(ingested)
    return Retriever.load(ingested)


@pytest.mark.parametrize("mode", ["hybrid", "dense", "bm25"])
def test_modes_return_topical_chunks(retriever, mode):
    hits = retriever.search("rust programming", k=4, mode=mode)
    assert hits and "rust" in hits[0].chunk["story_title"].lower()
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_thread_cap(retriever):
    retriever.settings.max_chunks_per_thread = 2
    hits = retriever.search("machine learning", k=8)
    per = {}
    for h in hits:
        per[h.chunk["story_id"]] = per.get(h.chunk["story_id"], 0) + 1
    assert max(per.values()) <= 2


def test_backend_mismatch_is_refused(ingested):
    build_index(ingested)
    ingested.embedding_backend = "openai"
    with pytest.raises(RuntimeError, match="Rebuild"):
        Retriever.load(ingested)