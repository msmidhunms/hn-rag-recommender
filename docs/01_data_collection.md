# Stage 1 — Data collection

Code: [`src/hnrag/ingest.py`](../src/hnrag/ingest.py), [`src/hnrag/text.py`](../src/hnrag/text.py)
Command: `hnrag ingest [--mode sample|full] [--topic rust] [--sample-stories 40]`

## Why this source

Recommendations on Hacker News live in **comments under "Ask HN" threads** such
as "Ask HN: Best books on distributed systems?". A thread title tells us the
topic; each comment usually names one to three books, courses, videos or
papers, often with a reason ("start here", "too heavy for a first book").
That makes it a good corpus for a recommender: opinions, with context.

We use the public **HN Algolia API**, which needs no key:

| Endpoint | Used for |
|---|---|
| `GET https://hn.algolia.com/api/v1/search?tags=ask_hn&restrictSearchableAttributes=title&query=…` | find threads whose *title* asks for books or resources |
| `GET https://hn.algolia.com/api/v1/items/<id>` | the whole thread, with every nested comment, in one call |

The official Firebase API (`hacker-news.firebaseio.com`) would need one request
per comment, so Algolia is far cheaper for whole threads.

## What gets downloaded

1. **Thread search.** A list of title phrases (`SEED_QUERIES` in `ingest.py`:
   "best books", "resources to learn", "textbook", "reading list", …) plus
   optional `--topic` phrases ("rust books", "learn rust", …). Only threads with
   at least `HNRAG_MIN_COMMENTS` (default 20) comments are kept.
2. **Thread fetch.** Each thread's full comment tree, cached as
   `data/<mode>/raw/items/<id>.json`. Re-running skips cached threads, so a
   crash halfway through a full download just resumes.
3. **Flatten and clean.** The tree becomes one record per comment (plus the
   thread's own question text). HTML is converted to plain text, but two
   signals are kept separately because they matter for recommending resources:
   - `links`: every `<a href>` the commenter pasted (course pages, videos, PDFs)
   - `emphasis`: text inside `<i>…</i>`, which HN users often use for book titles

## Sample vs full

| | `sample` (default) | `full` |
|---|---|---|
| Threads per query | first page of results (≤100) | every result, walking year by year from 2007 to get past Algolia's 1,000-hit cap per query |
| Threads kept | top `HNRAG_SAMPLE_STORIES` (default 40) by comment count | all |
| Typical size | ~40 threads, a few thousand comments, a few MB | thousands of threads, hundreds of thousands of comments |
| Use for | development, tests, evals | the deployed server |

Switch with `HNRAG_DATA_MODE=full` in `.env`, or `--mode full` per command. Each
mode writes to its own folder (`data/sample/…`, `data/full/…`), so the sample
used by the evals is never overwritten by a full download. Every later stage
(`hnrag index`, `hnrag serve`, `hnrag eval`) reads the same mode setting.

## Output files

```
data/<mode>/raw/items/<id>.json       cached API responses
data/<mode>/raw/stories.jsonl         one line per thread (title, points, num_comments, query that found it)
data/<mode>/raw/manifest.json         when, which queries, counts
data/<mode>/processed/documents.jsonl one line per comment (see below)
```

A document record:

```json
{
  "doc_id": "hn-12345678", "item_id": "12345678", "story_id": "12340000",
  "story_title": "Ask HN: Best books on distributed systems?",
  "kind": "comment", "author": "…", "created_at": "…", "depth": 1,
  "text": "Designing Data-Intensive Applications by Martin Kleppmann…",
  "links": ["https://…"], "emphasis": ["Designing Data-Intensive Applications"],
  "url": "https://news.ycombinator.com/item?id=12345678",
  "story_url": "https://news.ycombinator.com/item?id=12340000"
}
```

## Being polite to the API

`make_fetcher()` sends a plain User-Agent, waits 150 ms after each request,
uses at most 4 parallel thread fetches, and backs off exponentially on HTTP 429
or 5xx. A full download takes a while; run it once on the server and keep
`data/full/` on a persistent volume.

## Data is never committed

`data/` is in `.gitignore`. The tests use a small **synthetic** fixture
(`tests/fixtures/synthetic_hn.json`) shaped like the Algolia API. It was written
by hand, so it is not real Hacker News content and is only for exercising the
code offline.