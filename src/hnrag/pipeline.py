"""The full RAG pipeline: retrieve -> generate -> enrich for the UI."""

from __future__ import annotations

import logging
import time
from collections import Counter

from .config import Settings
from .generate import ExtractiveGenerator, LLMGenerator, render_answer
from .llm import LLM, LLMError
from .resources import normalize_title
from .retrieve import Retriever

log = logging.getLogger(__name__)


class Recommender:
    def __init__(self, retriever: Retriever, settings: Settings):
        self.retriever, self.settings = retriever, settings
        self.extractive = ExtractiveGenerator(settings.max_recommendations)
        self.llm_generator = None
        if settings.llm_provider != "none":
            self.llm_generator = LLMGenerator(LLM.from_settings(settings), settings.max_recommendations)
        # how many comments across the whole corpus name each resource
        self.corpus_mentions = Counter(
            normalize_title(r["title"]) for c in retriever.index.chunks for r in c.get("resources", []))

    @classmethod
    def load(cls, settings: Settings) -> "Recommender":
        return cls(Retriever.load(settings), settings)

    @property
    def generator_name(self) -> str:
        return self.llm_generator.name if self.llm_generator else self.extractive.name

    def recommend(self, query: str, k: int | None = None, retriever: str = "hybrid",
                  generator: str | None = None) -> dict:
        query = query.strip()
        t0 = time.perf_counter()
        hits = self.retriever.search(query, k=k, mode=retriever)
        t1 = time.perf_counter()

        use_llm = self.llm_generator is not None and generator != "extractive"
        warning = None
        if use_llm:
            try:
                result = self.llm_generator.generate(query, hits)
                used = self.llm_generator.name
            except LLMError as exc:
                log.warning("LLM failed, falling back to extractive: %s", exc)
                warning = f"The language model was unavailable ({exc}); showing extractive results."
                result, used = self.extractive.generate(query, hits), self.extractive.name
        else:
            result, used = self.extractive.generate(query, hits), self.extractive.name
        t2 = time.perf_counter()

        sources = [h.to_dict() | {"n": i} for i, h in enumerate(hits, 1)]
        for rec in result["recommendations"]:
            rec["corpus_mentions"] = self.corpus_mentions.get(normalize_title(rec["title"]), 0)
            rec["threads"] = sorted({sources[n - 1]["story_title"] for n in rec["sources"]})
            if not rec.get("url"):
                rec["url"] = next((r.get("url") for n in rec["sources"]
                                   for r in sources[n - 1]["resources"]
                                   if r.get("url") and normalize_title(r["title"]) == normalize_title(rec["title"])),
                                  None)
        return {
            "query": query,
            "summary": result["summary"],
            "recommendations": result["recommendations"],
            "answer": render_answer(result),
            "sources": sources,
            "generator": used,
            "retriever": retriever,
            "warning": warning,
            "timings_ms": {"retrieve": round((t1 - t0) * 1000, 1), "generate": round((t2 - t1) * 1000, 1)},
        }