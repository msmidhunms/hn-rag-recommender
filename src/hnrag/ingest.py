"""Stage 1 – data collection from Hacker News.

Source: the public HN Algolia API (no key needed).
  * search:  https://hn.algolia.com/api/v1/search
  * a thread with all its comments: https://hn.algolia.com/api/v1/items/<id>

What we collect: "Ask HN" threads whose title asks for books, courses or
learning resources ("Ask HN: Best books on distributed systems?"), plus every
comment in those threads. Comments are where the actual recommendations live.

Two modes (HNRAG_DATA_MODE or --mode):
  * sample – a fixed, small slice (default 40 threads, top by comment count),
             fast to download, used for development, tests and evals.
  * full   – every matching thread, walking each query year by year so we get
             past Algolia's 1,000-results-per-query cap. Use on a server.

Output (under data/<mode>/):
  raw/items/<id>.json          cached API responses (re-runs are incremental)
  raw/stories.jsonl            one line per thread
  processed/documents.jsonl    one line per comment, cleaned, with metadata
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Iterator

import httpx

from .config import Settings
from .text import clean_html

log = logging.getLogger(__name__)

ALGOLIA = "https://hn.algolia.com/api/v1"
HN_ITEM_URL = "https://news.ycombinator.com/item?id={id}"

# Title phrases for threads that ask for resources. Kept broad on purpose:
# the retriever, not the crawler, decides what is relevant to a topic.
SEED_QUERIES = [
    "book recommendations",
    "best books",
    "favorite books",
    "books every",
    "recommended reading",
    "reading list",
    "textbook",
    "best resources",
    "resources to learn",
    "how to learn",
    "best courses",
    "best tutorials",
    "learning resources",
    "papers every",
    "self-taught",
]

Fetcher = Callable[[str, dict], dict]


@dataclass
class IngestStats:
    stories: int = 0
    comments: int = 0
    documents: int = 0
    skipped_cached: int = 0


# --------------------------------------------------------------------------- HTTP
def make_fetcher(timeout: float = 30.0, retries: int = 4, delay: float = 0.15) -> Fetcher:
    """A small, polite JSON GET with retries and backoff."""
    client = httpx.Client(timeout=timeout, headers={"User-Agent": "hn-rag-recommender/0.1"})

    def fetch(url: str, params: dict | None = None) -> dict:
        backoff = 1.0
        for attempt in range(retries):
            try:
                resp = client.get(url, params=params)
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise httpx.HTTPStatusError("retryable", request=resp.request, response=resp)
                resp.raise_for_status()
                time.sleep(delay)
                return resp.json()
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if attempt == retries - 1:
                    raise
                log.warning("fetch failed (%s), retrying in %.1fs", exc, backoff)
                time.sleep(backoff)
                backoff *= 2
        raise RuntimeError("unreachable")

    return fetch


# ------------------------------------------------------------------------ search
def _search_pages(fetch: Fetcher, query: str, min_comments: int, extra_filter: str = "",
                  max_pages: int | None = None) -> Iterator[dict]:
    numeric = f"num_comments>={min_comments}"
    if extra_filter:
        numeric += "," + extra_filter
    page = 0
    while True:
        data = fetch(
            f"{ALGOLIA}/search",
            {
                "query": query,
                "tags": "ask_hn",
                "restrictSearchableAttributes": "title",
                "numericFilters": numeric,
                "hitsPerPage": 100,
                "page": page,
            },
        )
        yield from data.get("hits", [])
        page += 1
        if page >= data.get("nbPages", 0) or (max_pages is not None and page >= max_pages):
            break


def _year_windows(start_year: int = 2007) -> Iterator[str]:
    now = datetime.now(timezone.utc)
    for year in range(start_year, now.year + 1):
        lo = int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp())
        hi = int(datetime(year + 1, 1, 1, tzinfo=timezone.utc).timestamp())
        yield f"created_at_i>={lo},created_at_i<{hi}"


def find_stories(fetch: Fetcher, settings: Settings, queries: Iterable[str]) -> list[dict]:
    """Return de-duplicated thread metadata for the given title queries."""
    found: dict[str, dict] = {}
    for q in queries:
        if settings.data_mode == "full":
            windows = list(_year_windows())
            hits = (h for w in windows for h in _search_pages(fetch, q, settings.min_comments, w))
        else:
            hits = _search_pages(fetch, q, settings.min_comments, max_pages=1)
        for h in hits:
            sid = str(h.get("objectID") or h.get("story_id"))
            if sid and sid not in found:
                found[sid] = {
                    "story_id": sid,
                    "title": h.get("title") or "",
                    "author": h.get("author"),
                    "points": h.get("points") or 0,
                    "num_comments": h.get("num_comments") or 0,
                    "created_at": h.get("created_at"),
                    "query": q,
                }
        log.info("query %-22r -> %d threads so far", q, len(found))

    stories = sorted(found.values(), key=lambda s: s["num_comments"], reverse=True)
    if settings.data_mode != "full":
        stories = stories[: settings.sample_stories]
    return stories


# ------------------------------------------------------------------------- items
def fetch_item(fetch: Fetcher, story_id: str, cache_dir: Path) -> tuple[dict, bool]:
    """Fetch a full thread (story + nested comments), using the on-disk cache."""
    path = cache_dir / f"{story_id}.json"
    if path.exists():
        return json.loads(path.read_text()), True
    item = fetch(f"{ALGOLIA}/items/{story_id}", None)
    path.write_text(json.dumps(item))
    return item, False


def flatten_thread(item: dict) -> list[dict]:
    """Turn the nested Algolia item tree into one document per comment."""
    story_id = str(item.get("id"))
    title = item.get("title") or ""
    docs: list[dict] = []

    # The thread's own text (the question) is useful context too.
    if item.get("text"):
        c = clean_html(item["text"])
        docs.append(_doc(item, story_id, title, c, depth=0, kind="story"))

    def walk(node: dict, depth: int) -> None:
        for child in node.get("children") or []:
            if child.get("type") == "comment" and child.get("text"):
                c = clean_html(child["text"])
                if c.text:
                    docs.append(_doc(child, story_id, title, c, depth=depth, kind="comment"))
            walk(child, depth + 1)

    walk(item, 1)
    return docs


def _doc(node: dict, story_id: str, title: str, c, depth: int, kind: str) -> dict:
    nid = str(node.get("id"))
    return {
        "doc_id": f"hn-{nid}",
        "item_id": nid,
        "story_id": story_id,
        "story_title": title,
        "kind": kind,
        "author": node.get("author"),
        "created_at": node.get("created_at"),
        "depth": depth,
        "parent_id": str(node.get("parent_id")) if node.get("parent_id") else None,
        "text": c.text,
        "links": c.links,
        "emphasis": c.emphasis,
        "link_text": c.link_text,
        "url": HN_ITEM_URL.format(id=nid),
        "story_url": HN_ITEM_URL.format(id=story_id),
    }


# ---------------------------------------------------------------------- pipeline
def run_ingest(settings: Settings, topics: list[str] | None = None,
               fetch: Fetcher | None = None, workers: int = 4) -> IngestStats:
    fetch = fetch or make_fetcher()
    items_dir = settings.raw_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)

    queries = list(SEED_QUERIES)
    for t in topics or []:
        queries += [f"{t} books", f"learn {t}", f"{t} resources"]

    stories = find_stories(fetch, settings, queries)
    log.info("%d threads selected (mode=%s)", len(stories), settings.data_mode)

    stats = IngestStats(stories=len(stories))
    with (settings.raw_dir / "stories.jsonl").open("w") as f:
        for s in stories:
            f.write(json.dumps(s) + "\n")

    def load(s: dict):
        return fetch_item(fetch, s["story_id"], items_dir)

    with ThreadPoolExecutor(max_workers=workers) as pool, \
            (settings.processed_dir / "documents.jsonl").open("w") as out:
        for item, cached in pool.map(load, stories):
            stats.skipped_cached += int(cached)
            docs = flatten_thread(item)
            stats.comments += sum(d["kind"] == "comment" for d in docs)
            stats.documents += len(docs)
            for d in docs:
                out.write(json.dumps(d) + "\n")

    (settings.raw_dir / "manifest.json").write_text(json.dumps({
        "mode": settings.data_mode,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "queries": queries,
        "stats": stats.__dict__,
    }, indent=2))
    return stats


def load_documents(settings: Settings) -> list[dict]:
    path = settings.processed_dir / "documents.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `hnrag ingest` first.")
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]