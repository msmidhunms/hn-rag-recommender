"""Stage 2b – embeddings.

All backends return L2-normalised float32 vectors, so cosine similarity is a
plain dot product.

| backend                | model (default)            | where it runs                         |
|------------------------|----------------------------|---------------------------------------|
| sentence-transformers  | BAAI/bge-small-en-v1.5     | locally; Apple-Silicon GPU (MPS) or CPU |
| ollama                 | nomic-embed-text           | local Ollama server                   |
| openai                 | text-embedding-3-small     | OpenAI API (OPENAI_API_KEY)           |
| tfidf                  | TF-IDF + SVD (LSA), 256-d  | locally, no download; offline/testing |
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import Settings


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> None: ...
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...
    def save(self, directory: Path) -> None: ...


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


# ---------------------------------------------------------------- sentence-transformers
class SentenceTransformerEmbedder:
    # bge v1.5 models expect this instruction on queries (not on passages)
    BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer  # optional dependency
        import torch

        device = "mps" if torch.backends.mps.is_available() else (
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model
        self.name = f"sentence-transformers:{model}"
        self.model = SentenceTransformer(model, device=device)

    def fit(self, texts):  # nothing to fit
        pass

    def embed_documents(self, texts):
        return _normalize(self.model.encode(texts, batch_size=64, show_progress_bar=len(texts) > 500,
                                            normalize_embeddings=True))

    def embed_query(self, text):
        prefix = self.BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""
        return self.embed_documents([prefix + text])[0]

    def save(self, directory):
        pass


# ------------------------------------------------------------------------- ollama
class OllamaEmbedder:
    def __init__(self, model: str, host: str):
        import httpx

        self.model = model if model and "/" not in model else "nomic-embed-text"
        self.name = f"ollama:{self.model}"
        self.client = httpx.Client(base_url=host, timeout=120)
        self._nomic = "nomic" in self.model

    def _embed(self, texts):
        out = []
        for i in range(0, len(texts), 64):
            r = self.client.post("/api/embed", json={"model": self.model, "input": texts[i:i + 64]})
            r.raise_for_status()
            out.extend(r.json()["embeddings"])
        return _normalize(np.array(out))

    def fit(self, texts):
        pass

    def embed_documents(self, texts):
        return self._embed([("search_document: " if self._nomic else "") + t for t in texts])

    def embed_query(self, text):
        return self._embed([("search_query: " if self._nomic else "") + text])[0]

    def save(self, directory):
        pass


# ------------------------------------------------------------------------- openai
class OpenAIEmbedder:
    def __init__(self, model: str):
        import httpx

        self.model = model if model and "/" not in model else "text-embedding-3-small"
        self.name = f"openai:{self.model}"
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self.client = httpx.Client(base_url="https://api.openai.com/v1", timeout=120,
                                   headers={"Authorization": f"Bearer {key}"})

    def _embed(self, texts):
        out = []
        for i in range(0, len(texts), 256):
            r = self.client.post("/embeddings", json={"model": self.model, "input": texts[i:i + 256]})
            r.raise_for_status()
            out.extend(d["embedding"] for d in r.json()["data"])
        return _normalize(np.array(out))

    def fit(self, texts):
        pass

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed([text])[0]

    def save(self, directory):
        pass


# -------------------------------------------------------------------------- tfidf
class TfidfEmbedder:
    """Latent semantic analysis: TF-IDF then truncated SVD. No model download.

    Good enough to exercise the pipeline offline and in CI. Quality is well
    below a neural embedder, which the eval report makes visible.
    """

    FILE = "tfidf.pkl"

    def __init__(self, dims: int = 256):
        self.name = "tfidf-lsa"
        self.dims = dims
        self.vectorizer = None
        self.svd = None

    def fit(self, texts):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1,
                                          stop_words="english")
        x = self.vectorizer.fit_transform(texts)
        n = min(self.dims, x.shape[0] - 1, x.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=max(n, 2), random_state=0) if n >= 2 else None
        if self.svd is not None:
            self.svd.fit(x)

    def _transform(self, texts):
        x = self.vectorizer.transform(texts)
        return _normalize(self.svd.transform(x) if self.svd is not None else x.toarray())

    def embed_documents(self, texts):
        return self._transform(texts)

    def embed_query(self, text):
        return self._transform([text])[0]

    def save(self, directory):
        with (Path(directory) / self.FILE).open("wb") as f:
            pickle.dump({"vectorizer": self.vectorizer, "svd": self.svd, "dims": self.dims}, f)

    @classmethod
    def load(cls, directory: Path) -> "TfidfEmbedder":
        with (Path(directory) / cls.FILE).open("rb") as f:
            state = pickle.load(f)  # our own file, written by `hnrag index`
        e = cls(state["dims"])
        e.vectorizer, e.svd = state["vectorizer"], state["svd"]
        return e


def make_embedder(settings: Settings, index_dir: Path | None = None) -> Embedder:
    backend = settings.embedding_backend
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(settings.embedding_model)
    if backend == "ollama":
        return OllamaEmbedder(settings.embedding_model, settings.ollama_host)
    if backend == "openai":
        return OpenAIEmbedder(settings.embedding_model)
    if backend == "tfidf":
        if index_dir is not None and (Path(index_dir) / TfidfEmbedder.FILE).exists():
            return TfidfEmbedder.load(index_dir)
        return TfidfEmbedder()
    raise ValueError(f"unknown embedding backend: {backend}")