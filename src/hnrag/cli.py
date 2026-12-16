"""Command line entry point: `hnrag <command>`."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import get_settings


def _settings(args):
    return get_settings(
        data_mode=getattr(args, "mode", None),
        data_dir=getattr(args, "data_dir", None),
    )


def cmd_ingest(args) -> None:
    from .ingest import run_ingest

    s = _settings(args)
    if args.sample_stories:
        s.sample_stories = args.sample_stories
    fetch = None
    if args.fixture:  # offline demo: serve API-shaped JSON from a file
        fixture = json.loads(open(args.fixture).read())

        def fetch(url, params=None):
            if url.endswith("/search"):
                return fixture["search"]
            return fixture["items"][url.rsplit("/", 1)[-1]]
    stats = run_ingest(s, topics=args.topic, fetch=fetch)
    print(json.dumps({"mode": s.data_mode, **stats.__dict__}, indent=2))


def cmd_index(args) -> None:
    from .index import build_index

    s = _settings(args)
    if args.embedding_backend:
        s.embedding_backend = args.embedding_backend
    print(json.dumps(build_index(s), indent=2))


def cmd_search(args) -> None:
    s = _settings(args)
    if args.provider:
        s.llm_provider = args.provider
    if args.no_generate:
        from .retrieve import Retriever

        hits = Retriever.load(s).search(args.query, k=args.k, mode=args.retriever)
        for h in hits:
            c = h.chunk
            print(f"[{h.rank}] {h.score:.4f}  dense={h.dense_rank} bm25={h.bm25_rank}  {c['story_title']}")
            print("     " + c["text"][:200].replace("\n", " ") + ("…" if len(c["text"]) > 200 else ""))
            print("     " + c["url"])
        return
    from .pipeline import Recommender

    result = Recommender.load(s).recommend(args.query, k=args.k, retriever=args.retriever)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(result["summary"], "\n")
    for n, r in enumerate(result["recommendations"], 1):
        by = f" by {r['author']}" if r.get("author") else ""
        print(f"{n}. [{r['type']}] {r['title']}{by}  (sources: {r['sources']})")
        print(f"   {r['why']}")


def cmd_serve(args) -> None:
    from .api import serve

    s = _settings(args)
    if args.provider:
        s.llm_provider = args.provider
    print(f"HN Shelf on http://{args.host}:{args.port}  (mode={s.data_mode}, llm={s.llm_provider})")
    serve(args.host, args.port, s)


def cmd_eval(args) -> None:
    from .evaluation import DEFAULT_TESTSET, run_eval

    s = _settings(args)
    if args.judge_provider:
        s.judge_provider = args.judge_provider
    if args.judge_model:
        s.judge_model = args.judge_model
    if args.provider:
        s.llm_provider = args.provider
    summary = run_eval(
        s,
        testset_path=args.testset or DEFAULT_TESTSET,
        retrievers=tuple(args.retrievers.split(",")),
        ragas_retriever=None if args.no_ragas else args.ragas_retriever,
        generator=args.generator,
        limit=args.limit,
        out_dir=args.out,
        concurrency=args.concurrency,
    )
    print(json.dumps(summary, indent=2))
    print(f"\nReport: {summary['report_dir']}/report.md")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hnrag", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--mode", choices=["sample", "full"], help="data mode (default: HNRAG_DATA_MODE or sample)")
        sp.add_argument("--data-dir", help="data root (default: HNRAG_DATA_DIR or ./data)")

    sp = sub.add_parser("ingest", help="Stage 1: download HN threads and comments")
    common(sp)
    sp.add_argument("--topic", action="append", help="extra topic to search for (repeatable)")
    sp.add_argument("--sample-stories", type=int, help="threads to keep in sample mode")
    sp.add_argument("--fixture", help="offline demo: read API-shaped JSON from this file instead of the web")
    sp.set_defaults(func=cmd_ingest)

    sp = sub.add_parser("index", help="Stage 2: chunk, embed and index the documents")
    common(sp)
    sp.add_argument("--embedding-backend", choices=["sentence-transformers", "ollama", "openai", "tfidf"])
    sp.set_defaults(func=cmd_index)

    sp = sub.add_parser("search", help="Stages 3-4: retrieve (and generate) for a topic")
    common(sp)
    sp.add_argument("query")
    sp.add_argument("-k", type=int, default=None, help="chunks to retrieve")
    sp.add_argument("--retriever", default="hybrid", choices=["hybrid", "dense", "bm25"])
    sp.add_argument("--provider", choices=["ollama", "anthropic", "openai", "gemini", "none"])
    sp.add_argument("--no-generate", action="store_true", help="show retrieved chunks only")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_search)

    sp = sub.add_parser("serve", help="Stage 5: run the web UI and API")
    common(sp)
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8000)
    sp.add_argument("--provider", choices=["ollama", "anthropic", "openai", "gemini", "none"])
    sp.set_defaults(func=cmd_serve)

    sp = sub.add_parser("eval", help="Stage 6: retrieval + generator evaluation (deterministic + Ragas)")
    common(sp)
    sp.add_argument("--testset", help="JSONL test set (default evals/testset.jsonl)")
    sp.add_argument("--retrievers", default="hybrid,dense,bm25", help="comma list for deterministic metrics")
    sp.add_argument("--ragas-retriever", default="hybrid", help="retriever mode scored by Ragas")
    sp.add_argument("--no-ragas", action="store_true", help="deterministic metrics only (no LLM judge)")
    sp.add_argument("--generator", choices=["llm", "extractive"], help="force a generator")
    sp.add_argument("--provider", choices=["ollama", "anthropic", "openai", "gemini", "none"], help="generator provider")
    sp.add_argument("--judge-provider", choices=["ollama", "anthropic", "openai", "gemini"])
    sp.add_argument("--judge-model")
    sp.add_argument("--limit", type=int, help="first N questions only")
    sp.add_argument("--concurrency", type=int, default=4, help="parallel judge calls (use 1-2 for Ollama)")
    sp.add_argument("--out", help="report folder (default evals/reports/<timestamp>)")
    sp.set_defaults(func=cmd_eval)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args.func(args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())