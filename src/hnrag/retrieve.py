"""Stage 3 – retrieval.

Hybrid search: dense (semantic) + BM25 (keyword), fused with Reciprocal Rank
Fusion, then two light re-ranking rules.

Why hybrid: topic names are often rare tokens ("Rust", "Raft", "TLA+") that
BM25 nails and small embedders blur; while "how do computers work from first
principles" needs semantics. RRF needs no score calibration between the two.

Steps for a query q:
  1. dense query = "books, courses and resources to learn about {q}"
     (the corpus is people recommending resources; phrasing the query the same
     way lines it up with relevant comments)
  2. top `candidates` (50) from each retriever
  3. RRF: score(c) = Σ 1 / (rrf_k + rank_r(c)) over the retrievers that found c
  4. ×1.15 if the chunk names at least one resource (resources.py)
  5. at most `max_chunks_per_thread` chunks from any one thread, so one huge
     thread cannot crowd out the rest
  6. keep top_k
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Settings
from .embeddings import Embedder, make_embedder
from .index import Index

MODES = ("hybrid", "dense", "bm25")
RESOURCE_BOOST = 1.15


@dataclass
class RetrievedChunk:
    chunk: dict
    score: float
    rank: int
    dense_rank: int | None = None
    bm25_rank: int | None = None
    debug: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        c = self.chunk
        return {
            "chunk_id": c["chunk_id"],
            "item_id": c["item_id"],
            "story_id": c["story_id"],
            "story_title": c["story_title"],
            "author": c.get("author"),
            "created_at": c.get("created_at"),
            "url": c["url"],
            "story_url": c["story_url"],
            "text": c["text"],
            "resources": c.get("resources", []),
            "score": round(self.score, 5),
            "rank": self.rank,
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
        }


def dense_query_text(query: str) -> str:
    return f"books, courses and resources to learn about {query}"


class Retriever:
    def __init__(self, index: Index, embedder: Embedder, settings: Settings):
        self.index, self.embedder, self.settings = index, embedder, settings

    @classmethod
    def load(cls, settings: Settings) -> "Retriever":
        index = Index.load(settings)
        if index.meta.get("backend") != settings.embedding_backend:
            raise RuntimeError(
                f"index was built with '{index.meta.get('backend')}' embeddings but "
                f"HNRAG_EMBEDDING_BACKEND is '{settings.embedding_backend}'. "
                "Rebuild with `hnrag index` or change the setting.")
        return cls(index, make_embedder(settings, settings.index_dir), settings)

    def search(self, query: str, k: int | None = None, mode: str = "hybrid") -> list[RetrievedChunk]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        k = k or self.settings.top_k
        n = self.settings.candidates

        dense = []
        if mode in ("hybrid", "dense"):
            dense = self.index.dense_search(self.embedder.embed_query(dense_query_text(query)), n)
        bm25 = self.index.bm25_search(query, n) if mode in ("hybrid", "bm25") else []

        dense_rank = {i: r for r, (i, _) in enumerate(dense, 1)}
        bm25_rank = {i: r for r, (i, _) in enumerate(bm25, 1)}
        scores: dict[int, float] = {}
        for ranks in (dense_rank, bm25_rank):
            for i, r in ranks.items():
                scores[i] = scores.get(i, 0.0) + 1.0 / (self.settings.rrf_k + r)
        for i in scores:
            if self.index.chunks[i].get("resources"):
                scores[i] *= RESOURCE_BOOST

        per_thread: dict[str, int] = {}
        results: list[RetrievedChunk] = []
        for i in sorted(scores, key=scores.get, reverse=True):
            chunk = self.index.chunks[i]
            sid = chunk["story_id"]
            if per_thread.get(sid, 0) >= self.settings.max_chunks_per_thread:
                continue
            per_thread[sid] = per_thread.get(sid, 0) + 1
            results.append(RetrievedChunk(chunk=chunk, score=scores[i], rank=len(results) + 1,
                                          dense_rank=dense_rank.get(i), bm25_rank=bm25_rank.get(i)))
            if len(results) >= k:
                break
        return results