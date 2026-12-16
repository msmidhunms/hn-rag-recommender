"""Stage 5 – web API and UI.

  GET /                 the single-page UI (src/hnrag/static/)
  GET /api/health       index stats and which generator is active
  GET /api/topics       suggested topics for the chips under the search box
  GET /api/search?q=…   recommendations + the HN comments they came from
        &k=8 &retriever=hybrid|dense|bm25 &generator=llm|extractive

Run: `hnrag serve` (http://127.0.0.1:8000).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings, get_settings
from .pipeline import Recommender

STATIC = Path(__file__).parent / "static"

SUGGESTED_TOPICS = [
    "distributed systems", "compilers", "machine learning", "rust", "statistics",
    "operating systems", "databases", "system design", "linear algebra",
    "functional programming", "startups", "computer networking",
]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="HN RAG Recommender", version="0.1.0")

    @lru_cache(maxsize=1)
    def recommender() -> Recommender:
        return Recommender.load(settings)

    @app.get("/api/health")
    def health():
        try:
            r = recommender()
        except FileNotFoundError as exc:
            return {"ok": False, "error": str(exc)}
        return {
            "ok": True,
            "mode": settings.data_mode,
            "index": r.retriever.index.meta,
            "generator": r.generator_name,
        }

    @app.get("/api/topics")
    def topics():
        return {"topics": SUGGESTED_TOPICS}

    @app.get("/api/search")
    def search(
        q: str = Query(..., min_length=2, max_length=200),
        k: int = Query(None, ge=1, le=20),
        retriever: str = Query("hybrid", pattern="^(hybrid|dense|bm25)$"),
        generator: str = Query("llm", pattern="^(llm|extractive)$"),
    ):
        try:
            r = recommender()
        except FileNotFoundError as exc:
            raise HTTPException(503, str(exc)) from exc
        return r.recommend(q, k=k, retriever=retriever, generator=generator)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    return app


def serve(host: str = "127.0.0.1", port: int = 8000, settings: Settings | None = None) -> None:
    import uvicorn

    uvicorn.run(create_app(settings), host=host, port=port)