"""Thin LLM clients over plain HTTP (no SDKs needed to run the app).

Providers:
  ollama     local, default. `ollama pull qwen2.5:7b` (≈4.7 GB, fine on a 16 GB M4 Air)
  anthropic  ANTHROPIC_API_KEY
  openai     OPENAI_API_KEY
  gemini     GEMINI_API_KEY (Google's OpenAI-compatible endpoint)
  none       no LLM; the extractive generator is used instead
"""

from __future__ import annotations

import os

import httpx

from .config import Settings


OPENAI_URL = "https://api.openai.com/v1"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, provider: str, model: str, ollama_host: str = "http://localhost:11434",
                 timeout: float = 180.0):
        self.provider, self.model = provider, model
        self.timeout = timeout
        self.ollama_host = ollama_host.rstrip("/")

    @classmethod
    def from_settings(cls, s: Settings) -> "LLM":
        return cls(s.llm_provider, s.resolved_llm_model(), s.ollama_host)

    def chat(self, system: str, user: str, json_mode: bool = True, temperature: float = 0.2,
             max_tokens: int = 1500) -> str:
        try:
            if self.provider == "ollama":
                return self._ollama(system, user, json_mode, temperature, max_tokens)
            if self.provider == "openai":
                return self._openai(system, user, json_mode, temperature, max_tokens)
            if self.provider == "gemini":
                # json_mode off: Gemini's compat layer does not document json_object; the parser finds the JSON
                return self._openai(system, user, False, temperature, max_tokens,
                                    url=GEMINI_URL, key_env="GEMINI_API_KEY")
            if self.provider == "anthropic":
                return self._anthropic(system, user, max_tokens)
        except httpx.HTTPError as exc:
            raise LLMError(f"{self.provider} request failed: {exc}") from exc
        raise LLMError(f"unknown provider {self.provider!r}")

    def _ollama(self, system, user, json_mode, temperature, max_tokens):
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 8192},
        }
        if json_mode:
            body["format"] = "json"
        r = httpx.post(f"{self.ollama_host}/api/chat", json=body, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["message"]["content"]

    def _openai(self, system, user, json_mode, temperature, max_tokens,
                url=OPENAI_URL, key_env="OPENAI_API_KEY"):
        key = os.environ.get(key_env) or _missing(key_env)
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = httpx.post(f"{url}/chat/completions", json=body, timeout=self.timeout,
                       headers={"Authorization": f"Bearer {key}"})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def _anthropic(self, system, user, max_tokens):
        key = os.environ.get("ANTHROPIC_API_KEY") or _missing("ANTHROPIC_API_KEY")
        body = {
            "model": self.model,
            "system": system,
            # current Claude models always think and reject `temperature`; thinking shares max_tokens
            "max_tokens": max(max_tokens, 16000),
            "messages": [{"role": "user", "content": user}],
        }
        r = httpx.post("https://api.anthropic.com/v1/messages", json=body, timeout=self.timeout,
                       headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"] if b.get("type") == "text")


def _missing(name: str):
    raise LLMError(f"{name} is not set (see .env.example)")