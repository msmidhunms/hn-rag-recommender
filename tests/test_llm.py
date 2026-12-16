"""Provider request shapes, checked offline by faking httpx.post."""

import httpx
import pytest

from hnrag import llm as llm_mod
from hnrag.config import DEFAULT_MODELS
from hnrag.llm import GEMINI_URL, LLM, LLMError


@pytest.fixture()
def captured(monkeypatch):
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append({"url": url, "json": json, "headers": headers})
        body = ({"content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "{}"}]}
                if "anthropic" in url else {"choices": [{"message": {"content": "{}"}}]})
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(llm_mod.httpx, "post", fake_post)
    return calls


def test_gemini_uses_openai_compatible_endpoint(captured, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    assert LLM("gemini", DEFAULT_MODELS["gemini"]).chat("sys", "hi") == "{}"
    call = captured[0]
    assert call["url"] == f"{GEMINI_URL}/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer g-key"
    assert call["json"]["model"] == DEFAULT_MODELS["gemini"]
    assert "response_format" not in call["json"]


def test_anthropic_sends_no_temperature_and_skips_thinking(captured, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key")
    assert LLM("anthropic", DEFAULT_MODELS["anthropic"]).chat("sys", "hi", max_tokens=1500) == "{}"
    body = captured[0]["json"]
    assert "temperature" not in body and body["max_tokens"] >= 16000


def test_missing_gemini_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        LLM("gemini", "m").chat("sys", "hi")


@pytest.mark.parametrize("provider", ["gemini", "anthropic"])
def test_judge_builds_without_network(settings, monkeypatch, provider):
    pytest.importorskip("ragas")
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key")
    if provider == "anthropic":
        pytest.importorskip("sentence_transformers")  # anthropic judge embeds locally
    from hnrag.evaluation import make_judge

    settings.judge_provider = provider
    llm, emb = make_judge(settings)
    assert llm is not None and emb is not None
