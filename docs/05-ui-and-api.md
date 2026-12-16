# Stage 5 — Web UI and API

Code: [`api.py`](../src/hnrag/api.py), [`static/`](../src/hnrag/static/)
Command: `hnrag serve [--port 8000] [--provider ollama|anthropic|openai|gemini|none]` → http://127.0.0.1:8000

## API

| Endpoint | Returns |
|---|---|
| `GET /api/health` | `{ok, mode, index: meta.json, generator}`; `ok: false` with a hint if no index exists yet |
| `GET /api/topics` | topic suggestions for the chips under the search box |
| `GET /api/search?q=…&k=8&retriever=hybrid\|dense\|bm25&generator=llm\|extractive` | the pipeline result: `summary`, `recommendations[]`, `sources[]`, `answer`, `generator`, `warning`, `timings_ms` |

The index and models load once, on the first request (`lru_cache`), so the
server starts instantly and the first search takes a few seconds longer.
FastAPI validates inputs (2–200 characters, `k` 1–20, known modes) and returns
503 with a clear message when the index has not been built.

Interactive API docs are at `/docs` (FastAPI's Swagger UI).

## UI ("HN Shelf")

A single page with no build step: `index.html`, `styles.css` and an ES module
`app.js`. It was designed for one job: type a topic, see what to read, and
check where each suggestion came from.

- **Search**: a large search box (press `/` to focus from anywhere), topic chips,
  and a collapsible "Search options" row for retriever mode, generator and
  number of comments. The query is kept in the URL (`/?q=rust`), so results
  can be bookmarked and the back button works.
- **Summary card**: the generator's 2–3 sentence answer, plus how many comments
  and discussions it drew on and which generator and retriever ran.
- **Recommendation cards**: type badge (book, course, video, paper, article,
  repo, tool, each with its own colour), title, author, why, a link when a
  commenter posted one, "named in N comments" across the whole corpus, and a
  grounding badge: "✓ in sources" when the title appears in the cited comment,
  "check source" when it does not. Filter tabs by type appear when the results
  mix types.
- **Citations**: each card's `[n]` buttons scroll to and highlight that comment
  in the side panel.
- **"From the discussions" panel**: every retrieved comment with its thread
  (linking to the thread on news.ycombinator.com), author, year, a link to the
  comment itself, and its rank in the dense and BM25 retrievers. Long comments
  are clamped; click to expand.
- **States**: loading skeletons, an empty state, an error banner, and a warning
  banner when the LLM was unavailable and the extractive generator answered.
- **Light and dark** themes (follows the system, with a toggle that is
  remembered), responsive down to phone width, reduced-motion respected.

Safety: every string from the API is inserted with `textContent`, never
`innerHTML`, so a comment containing markup cannot inject script. Only
`http(s)` links are rendered as links.

## How it was tested

`tests/test_api.py` exercises every endpoint with FastAPI's TestClient. The UI
logic was smoke-tested in jsdom against real responses from `hnrag serve` on
the synthetic fixture (cards, filters, citation highlighting). It has not been
checked in a real browser from the build environment, which had no browser;
open it locally and look.