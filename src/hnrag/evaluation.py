"""Stage 6 – evaluation.

Two layers, so you always get a number even without an LLM judge:

1. Deterministic metrics (no LLM, no key, seconds to run)
   retrieval  resource_hit@k     any reference resource appears in the retrieved comments
              resource_recall@k  share of reference resources that appear in them
              resource_mrr       1 / rank of the first comment naming a reference resource
   generator  grounded_rate      share of recommendations whose title is in a cited comment
              reference_coverage share of reference resources the answer recommends
              n_recommendations

2. Ragas metrics (LLM-as-judge, ragas>=0.4 `metrics.collections`)
   retrieval  context_precision  (ContextPrecisionWithReference) are relevant comments ranked high?
              context_recall     (ContextRecall) do the comments support every claim in the reference?
   generator  faithfulness       (Faithfulness) is every claim in the answer supported by the comments?
              answer_relevancy   (AnswerRelevancy) does the answer address the topic?

The test set (evals/testset.jsonl) has, per topic, a reference answer and the
reference resources, each with aliases ("SICP"). See docs/06-evaluation.md.
"""

from __future__ import annotations

import asyncio
import csv
import os
import json
import logging
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import Settings
from .pipeline import Recommender
from .resources import normalize_title

log = logging.getLogger(__name__)

# Ragas sends anonymous usage analytics by default; keep eval runs private.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

DEFAULT_TESTSET = Path(__file__).resolve().parents[2] / "evals" / "testset.jsonl"
RAGAS_METRICS = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")


# ----------------------------------------------------------------------- test set
def load_testset(path: Path | str = DEFAULT_TESTSET, limit: int | None = None) -> list[dict]:
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit] if limit else rows


def _names(resource: dict) -> list[str]:
    return [normalize_title(n) for n in [resource["title"], *resource.get("aliases", [])] if normalize_title(n)]


def _mentions(text_norm: str, resource: dict) -> bool:
    padded = f" {text_norm} "
    return any(f" {n} " in padded for n in _names(resource))


# ------------------------------------------------------------------ deterministic
def retrieval_metrics(contexts: list[str], reference_resources: list[dict]) -> dict:
    norm = [normalize_title(c) for c in contexts]
    found = [r for r in reference_resources if any(_mentions(c, r) for c in norm)]
    first = next((i for i, c in enumerate(norm, 1)
                  if any(_mentions(c, r) for r in reference_resources)), None)
    n = len(reference_resources) or 1
    return {
        "resource_hit@k": 1.0 if found else 0.0,
        "resource_recall@k": len(found) / n,
        "resource_mrr": 1.0 / first if first else 0.0,
    }


def generator_metrics(recommendations: list[dict], reference_resources: list[dict]) -> dict:
    rec_titles = " | ".join(normalize_title(r["title"]) for r in recommendations)
    covered = [r for r in reference_resources if _mentions(rec_titles, r)]
    return {
        "grounded_rate": (sum(bool(r.get("grounded")) for r in recommendations) / len(recommendations))
        if recommendations else 0.0,
        "reference_coverage": len(covered) / (len(reference_resources) or 1),
        "n_recommendations": float(len(recommendations)),
    }


# -------------------------------------------------------------------------- ragas
def make_judge(settings: Settings):
    """Return (llm, embeddings) for Ragas from HNRAG_JUDGE_* (falls back to the generator)."""
    from ragas.llms.base import llm_factory

    provider = settings.judge_provider or settings.llm_provider
    if provider == "none":
        raise RuntimeError("Ragas needs an LLM judge. Set HNRAG_JUDGE_PROVIDER (ollama, openai, anthropic or gemini).")
    from .config import DEFAULT_MODELS

    model = settings.judge_model or (settings.llm_model if provider == settings.llm_provider else "") \
        or DEFAULT_MODELS[provider]

    if provider == "openai":
        from openai import AsyncOpenAI
        from ragas.embeddings import OpenAIEmbeddings

        client = AsyncOpenAI()
        return llm_factory(model, provider="openai", client=client), \
            OpenAIEmbeddings(client=client, model="text-embedding-3-small")

    if provider == "ollama":
        import instructor
        from openai import AsyncOpenAI
        from ragas.embeddings import OpenAIEmbeddings

        client = AsyncOpenAI(base_url=settings.ollama_host.rstrip("/") + "/v1", api_key="ollama")
        llm = llm_factory(model, provider="openai", client=client, mode=instructor.Mode.JSON)
        return llm, OpenAIEmbeddings(client=client, model="nomic-embed-text")

    if provider == "gemini":
        import os

        import instructor
        from openai import AsyncOpenAI
        from ragas.embeddings import OpenAIEmbeddings

        from .llm import GEMINI_URL

        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (see .env.example)")
        client = AsyncOpenAI(base_url=GEMINI_URL, api_key=key)
        # MD_JSON: plain prompting, since forced tool_choice / json_object are not documented for Gemini's compat layer
        llm = llm_factory(model, provider="openai", client=client, mode=instructor.Mode.MD_JSON)
        return llm, OpenAIEmbeddings(client=client, model="gemini-embedding-001")

    if provider == "anthropic":
        from anthropic import AsyncAnthropic
        from ragas.embeddings import HuggingFaceEmbeddings

        llm = llm_factory(model, provider="anthropic", client=AsyncAnthropic(), max_tokens=2048)
        emb_model = settings.embedding_model if settings.embedding_backend == "sentence-transformers" \
            else "BAAI/bge-small-en-v1.5"
        return llm, HuggingFaceEmbeddings(model=emb_model)

    raise ValueError(f"unknown judge provider {provider!r}")


def build_ragas_metrics(llm, embeddings) -> dict:
    from ragas.metrics.collections import (AnswerRelevancy, ContextPrecisionWithReference,
                                           ContextRecall, Faithfulness)

    return {
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
    }


def ragas_question(row: dict) -> str:
    """The Ragas `user_input`: the topic phrased as the request users make."""
    return f"What books and learning resources do people recommend for {row['user_input']}?"


async def _score_record(metrics: dict, rec: dict, sem: asyncio.Semaphore) -> dict:
    out: dict[str, Any] = {}
    q, ctx, ans, ref = rec["ragas_question"], rec["retrieved_contexts"], rec["response"], rec["reference"]
    calls = {
        "context_precision": lambda m: m.ascore(user_input=q, reference=ref, retrieved_contexts=ctx),
        "context_recall": lambda m: m.ascore(user_input=q, retrieved_contexts=ctx, reference=ref),
        "faithfulness": lambda m: m.ascore(user_input=q, response=ans, retrieved_contexts=ctx),
        "answer_relevancy": lambda m: m.ascore(user_input=q, response=ans),
    }
    for name, metric in metrics.items():
        async with sem:
            try:
                result = await calls[name](metric)
                out[name] = float(result.value) if result.value is not None else None
            except Exception as exc:  # one failed judge call should not sink the run
                log.warning("%s failed on %s: %s", name, rec["id"], exc)
                out[name] = None
    return out


def run_ragas(records: list[dict], metrics: dict, concurrency: int = 4) -> list[dict]:
    async def main():
        sem = asyncio.Semaphore(concurrency)
        return await asyncio.gather(*(_score_record(metrics, r, sem) for r in records))

    return asyncio.run(main())


# ------------------------------------------------------------------------ runner
def collect(recommender: Recommender, testset: list[dict], retriever: str, generator: str | None) -> list[dict]:
    records = []
    for row in testset:
        out = recommender.recommend(row["user_input"], retriever=retriever, generator=generator)
        contexts = [s["text"] for s in out["sources"]]
        records.append({
            "id": row["id"],
            "user_input": row["user_input"],
            "ragas_question": ragas_question(row),
            "retriever": retriever,
            "generator": out["generator"],
            "retrieved_contexts": contexts,
            "response": out["answer"],
            "reference": row["reference"],
            "reference_resources": row["reference_resources"],
            "recommendations": out["recommendations"],
            **retrieval_metrics(contexts, row["reference_resources"]),
            **generator_metrics(out["recommendations"], row["reference_resources"]),
        })
    return records


def _mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return round(statistics.fmean(vals), 4) if vals else None


DET_METRICS = ("resource_hit@k", "resource_recall@k", "resource_mrr",
               "grounded_rate", "reference_coverage", "n_recommendations")


def run_eval(settings: Settings, testset_path: Path | str = DEFAULT_TESTSET,
             retrievers: tuple[str, ...] = ("hybrid", "dense", "bm25"),
             ragas_retriever: str | None = "hybrid", generator: str | None = None,
             limit: int | None = None, out_dir: Path | None = None,
             judge=None, concurrency: int = 4) -> dict:
    """Run the eval and write a report folder. Returns the summary dict.

    `judge` = (llm, embeddings) overrides make_judge (used by tests).
    `ragas_retriever=None` skips Ragas and reports deterministic metrics only.
    """
    t0 = time.time()
    testset = load_testset(testset_path, limit)
    recommender = Recommender.load(settings)

    all_records: list[dict] = []
    for mode in retrievers:
        all_records += collect(recommender, testset, mode, generator)

    ragas_error = None
    if ragas_retriever:
        targets = [r for r in all_records if r["retriever"] == ragas_retriever]
        try:
            llm, emb = judge or make_judge(settings)
            scores = run_ragas(targets, build_ragas_metrics(llm, emb), concurrency)
            for rec, sc in zip(targets, scores):
                rec.update(sc)
        except Exception as exc:
            ragas_error = f"{type(exc).__name__}: {exc}"
            log.error("Ragas skipped: %s", ragas_error)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data_mode": settings.data_mode,
        "index": recommender.retriever.index.meta.get("embedder"),
        "chunks": recommender.retriever.index.meta.get("chunks"),
        "generator": all_records[0]["generator"] if all_records else None,
        "judge": None if not ragas_retriever or ragas_error else
        (settings.judge_provider or settings.llm_provider) + ":" + (settings.judge_model or settings.resolved_llm_model()),
        "questions": len(testset),
        "top_k": settings.top_k,
        "ragas_error": ragas_error,
        "by_retriever": {
            mode: {m: _mean(r.get(m) for r in all_records if r["retriever"] == mode)
                   for m in DET_METRICS + RAGAS_METRICS}
            for mode in retrievers
        },
        "seconds": round(time.time() - t0, 1),
    }
    out_dir = Path(out_dir or Path("evals/reports") / datetime.now().strftime("%Y%m%d-%H%M%S"))
    write_report(out_dir, summary, all_records)
    summary["report_dir"] = str(out_dir)
    return summary


# ------------------------------------------------------------------------ report
def write_report(out_dir: Path, summary: dict, records: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "records.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cols = ["id", "user_input", "retriever", "generator", *DET_METRICS, *RAGAS_METRICS]
    with (out_dir / "scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow(r)
    (out_dir / "report.md").write_text(render_markdown(summary, records))


def _fmt(v) -> str:
    return "–" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def render_markdown(summary: dict, records: list[dict]) -> str:
    modes = list(summary["by_retriever"])
    lines = [
        "# Evaluation report",
        "",
        f"- Created: {summary['created_at']}",
        f"- Data: `{summary['data_mode']}` ({summary['chunks']} chunks), embedder `{summary['index']}`",
        f"- Generator: `{summary['generator']}` · Ragas judge: `{summary['judge'] or 'not run'}`",
        f"- Questions: {summary['questions']} · top_k: {summary['top_k']} · took {summary['seconds']} s",
    ]
    if summary.get("ragas_error"):
        lines += ["", f"> Ragas did not run: {summary['ragas_error']}"]
    lines += ["", "## Retrieval", "", "| metric | " + " | ".join(modes) + " |",
              "|---|" + "---|" * len(modes)]
    for m in ("resource_hit@k", "resource_recall@k", "resource_mrr", "context_precision", "context_recall"):
        lines.append(f"| {m} | " + " | ".join(_fmt(summary['by_retriever'][mode][m]) for mode in modes) + " |")
    lines += ["", "## Generation", "", "| metric | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
    for m in ("faithfulness", "answer_relevancy", "grounded_rate", "reference_coverage", "n_recommendations"):
        lines.append(f"| {m} | " + " | ".join(_fmt(summary['by_retriever'][mode][m]) for mode in modes) + " |")

    main = [r for r in records if r["retriever"] == modes[0]]
    lines += ["", f"## Per question ({modes[0]})", "",
              "| id | topic | hit | recall | mrr | ctx prec | ctx rec | faithful | relevancy | grounded | coverage |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in main:
        lines.append("| " + " | ".join([
            r["id"], r["user_input"], _fmt(r["resource_hit@k"]), _fmt(r["resource_recall@k"]),
            _fmt(r["resource_mrr"]), _fmt(r.get("context_precision")), _fmt(r.get("context_recall")),
            _fmt(r.get("faithfulness")), _fmt(r.get("answer_relevancy")), _fmt(r["grounded_rate"]),
            _fmt(r["reference_coverage"])]) + " |")
    lines += ["", "Metric definitions: docs/06-evaluation.md", ""]
    return "\n".join(lines)