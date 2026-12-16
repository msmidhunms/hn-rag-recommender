import json

import pytest

from hnrag.generate import LLMGenerator, is_grounded, validate, _extract_json
from hnrag.index import build_index
from hnrag.llm import LLM, LLMError
from hnrag.pipeline import Recommender
from hnrag.retrieve import RetrievedChunk


def _chunk(text, sid="1"):
    return RetrievedChunk(chunk={"text": text, "story_id": sid, "story_title": "Ask HN: x"}, score=1, rank=1)


def test_extract_json_tolerates_fences_and_chatter():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert _extract_json('Sure! {"a": 2} hope that helps') == {"a": 2}


def test_validate_drops_uncited_and_checks_grounding():
    chunks = [_chunk("Read Crafting Interpreters by Robert Nystrom."), _chunk("SICP is great.")]
    out = validate({"summary": "s", "recommendations": [
        {"title": "Crafting Interpreters", "type": "book", "why": "w", "sources": [1]},
        {"title": "The Dragon Book", "type": "book", "why": "w", "sources": [2]},
        {"title": "No citation", "type": "book", "why": "w", "sources": []},
        {"title": "Bad index", "type": "weird", "why": "w", "sources": [9]},
    ]}, chunks, max_recs=6)
    titles = [r["title"] for r in out["recommendations"]]
    assert titles == ["Crafting Interpreters", "The Dragon Book"]
    assert out["recommendations"][0]["grounded"] is True
    assert out["recommendations"][1]["grounded"] is False


def test_is_grounded_partial_words():
    assert is_grounded("Designing Data Intensive Applications", ["designing data-intensive applications rocks"])
    assert not is_grounded("Some Other Book", ["nothing here"])


class FakeLLM(LLM):
    def __init__(self, reply):
        super().__init__("fake", "fake")
        self.reply = reply

    def chat(self, system, user, **kw):
        assert "[1]" in user and "Topic:" in user
        return self.reply


def test_llm_generator_with_fake_llm():
    reply = json.dumps({"summary": "ok", "recommendations": [
        {"title": "Crafting Interpreters", "type": "book", "why": "hands-on", "sources": [1]}]})
    out = LLMGenerator(FakeLLM(reply)).generate("compilers", [_chunk("Crafting Interpreters is fun")])
    assert out["recommendations"][0]["grounded"]


def test_extractive_pipeline_end_to_end(ingested):
    build_index(ingested)
    rec = Recommender.load(ingested)
    out = rec.recommend("compilers and interpreters", k=5)
    assert out["generator"] == "extractive"
    titles = [r["title"].lower() for r in out["recommendations"]]
    assert any("crafting interpreters" in t for t in titles)
    for r in out["recommendations"]:
        assert all(1 <= n <= len(out["sources"]) for n in r["sources"])
        assert r["corpus_mentions"] >= 1
    assert out["answer"].startswith(out["summary"])


def test_llm_failure_falls_back_to_extractive(ingested):
    build_index(ingested)
    ingested.llm_provider = "ollama"
    ingested.ollama_host = "http://127.0.0.1:9"  # nothing listens here
    out = Recommender.load(ingested).recommend("rust")
    assert out["generator"] == "extractive" and out["warning"]