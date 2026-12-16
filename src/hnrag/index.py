"""Stage 2c – the index.

A deliberately simple, transparent store:

  data/<mode>/index/chunks.jsonl     chunk text + metadata (one per line)
  data/<mode>/index/embeddings.npy   float32 matrix, row i = chunk i, L2-normalised
  data/<mode>/index/meta.json        embedder name, dimension, counts, build time
  data/<mode>/index/tfidf.pkl        only for the tfidf backend

Dense search is a brute-force dot product with numpy, which is exact and fast
up to a few hundred thousand chunks (a full HN download fits). BM25 is rebuilt
in memory at load time from `embed_text` (a few seconds for the full set).
If the corpus outgrows this, swap `Index.dense_search` for FAISS or LanceDB;
nothing else changes.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import chunk_documents
from .config import Settings
from .embeddings import Embedder, make_embedder
from .ingest import load_documents

_TOKEN = re.compile(r"[a-z0-9+#]+")
_STOP = set("""a an and are as at be but by for from has have i if in into is it its of on or
so that the their there these this to was were will with you your what which who how why
ask hn best good great any some all can do does just like would also my me we our""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def build_index(settings: Settings, embedder: Embedder | None = None) -> dict:
    t0 = time.time()
    docs = load_documents(settings)
    chunks = chunk_documents(docs, settings)
    if not chunks:
        raise RuntimeError("no chunks produced; is documents.jsonl empty?")
    texts = [c["embed_text"] for c in chunks]

    embedder = embedder or make_embedder(settings)
    embedder.fit(texts)
    vectors = embedder.embed_documents(texts)

    out = settings.index_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / "chunks.jsonl").open("w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    np.save(out / "embeddings.npy", vectors.astype(np.float32))
    embedder.save(out)
    meta = {
        "embedder": embedder.name,
        "backend": settings.embedding_backend,
        "dim": int(vectors.shape[1]),
        "documents": len(docs),
        "chunks": len(chunks),
        "chunks_with_resources": sum(bool(c["resources"]) for c in chunks),
        "threads": len({c["story_id"] for c in chunks}),
        "mode": settings.data_mode,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "seconds": round(time.time() - t0, 2),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


@dataclass
class Index:
    chunks: list[dict]
    vectors: np.ndarray
    meta: dict
    bm25: BM25Okapi

    @classmethod
    def load(cls, settings: Settings) -> "Index":
        d = settings.index_dir
        if not (d / "meta.json").exists():
            raise FileNotFoundError(f"no index in {d}. Run `hnrag index` first.")
        with (d / "chunks.jsonl").open() as f:
            chunks = [json.loads(line) for line in f if line.strip()]
        vectors = np.load(d / "embeddings.npy")
        meta = json.loads((d / "meta.json").read_text())
        bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in chunks])
        return cls(chunks=chunks, vectors=vectors, meta=meta, bm25=bm25)

    def dense_search(self, query_vec: np.ndarray, n: int) -> list[tuple[int, float]]:
        scores = self.vectors @ query_vec.astype(np.float32)
        n = min(n, len(scores))
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]

    def bm25_search(self, query: str, n: int) -> list[tuple[int, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        n = min(n, len(scores))
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]