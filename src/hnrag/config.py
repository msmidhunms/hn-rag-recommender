"""Central settings, read from environment variables (and an optional .env file).

Every knob in the pipeline lives here so that the same code runs on a laptop
(sample data, local models) and on a server (full data, any provider).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


@dataclass
class Settings:
    # data
    data_mode: str = field(default_factory=lambda: _env("HNRAG_DATA_MODE", "sample"))
    data_dir: Path = field(default_factory=lambda: Path(_env("HNRAG_DATA_DIR", "data")))

    # sample-mode limits (full mode ignores these)
    sample_stories: int = field(default_factory=lambda: _env_int("HNRAG_SAMPLE_STORIES", 40))
    min_comments: int = field(default_factory=lambda: _env_int("HNRAG_MIN_COMMENTS", 20))

    # chunking
    chunk_chars: int = field(default_factory=lambda: _env_int("HNRAG_CHUNK_CHARS", 1200))
    chunk_overlap_paragraphs: int = 1
    min_chunk_chars: int = 60

    # embeddings
    embedding_backend: str = field(
        default_factory=lambda: _env("HNRAG_EMBEDDING_BACKEND", "sentence-transformers")
    )
    embedding_model: str = field(
        default_factory=lambda: _env("HNRAG_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )

    # retrieval
    top_k: int = field(default_factory=lambda: _env_int("HNRAG_TOP_K", 8))
    candidates: int = 50
    rrf_k: int = 60
    max_chunks_per_thread: int = 3

    # generation
    llm_provider: str = field(default_factory=lambda: _env("HNRAG_LLM_PROVIDER", "ollama"))
    llm_model: str = field(default_factory=lambda: _env("HNRAG_LLM_MODEL", ""))
    ollama_host: str = field(default_factory=lambda: _env("OLLAMA_HOST", "http://localhost:11434"))
    max_recommendations: int = 6

    # eval judge (defaults to the generator)
    judge_provider: str = field(default_factory=lambda: _env("HNRAG_JUDGE_PROVIDER", ""))
    judge_model: str = field(default_factory=lambda: _env("HNRAG_JUDGE_MODEL", ""))

    # ---- derived paths ----
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / self.data_mode / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / self.data_mode / "processed"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / self.data_mode / "index"

    def resolved_llm_model(self) -> str:
        if self.llm_model:
            return self.llm_model
        return DEFAULT_MODELS.get(self.llm_provider, "")


DEFAULT_MODELS = {
    "ollama": "qwen2.5:7b",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-opus-5-5",
    "gemini": "gemini-3.8-flash",
    "none": "",
}


def get_settings(**overrides) -> Settings:
    s = Settings()
    for key, value in overrides.items():
        if value is not None:
            setattr(s, key, Path(value) if key == "data_dir" else value)
    return s