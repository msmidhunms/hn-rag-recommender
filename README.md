# HN Reads: Book and Article Recommendations from Hacker News

[![tests](https://github.com/msmidhunms/hn-rag-recommender/actions/workflows/tests.yml/badge.svg)](https://github.com/msmidhunms/hn-rag-recommender/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![Evals](https://img.shields.io/badge/evals-Ragas-orange.svg)](evals/sample_report/)

This is a small project to recommend books, articles, courses, videos and papers, using Hacker News as the data source.

The idea is simple. HN has years of good discussions where people share the books and resources they actually liked. I wanted to pull all that out and make it searchable. You type a topic like "distributed systems", "compilers" or "statistics", and you get back what HN commenters have recommended for it, each with a short reason and links to the comments it came from.

I have also added evaluation, so retrieval and generation are checked separately, with simple deterministic metrics and [Ragas](https://docs.ragas.io/).

![Web UI showing recommendations for "linear algebra": book cards with citations on the left, the source HN comments on the right](docs/images/ui-screenshot.png)

*Results for "linear algebra" on the sample data (40 threads, ~11.6k comments) with local `qwen2.5:7b` via Ollama.*

### Demo

[![Demo: searching "machine learning" in the web UI and getting recommendations with their source comments](docs/videos/demo.gif)](docs/videos/demo.mp4)

*A search for "machine learning" over 200 threads (~24.6k comments), played at 2× speed. Click the GIF to open the sharper MP4 version.*

## How it works

```
HN Ask threads ─► ingest ─► chunk + tag resources ─► embed ─► index
                                                               │
topic ─► hybrid retrieve (dense + BM25, RRF) ─► LLM with citations ─► UI / API
                                                               │
testset ─► deterministic metrics + Ragas (context precision/recall, faithfulness, relevancy) ─► report
```

1. Download "Ask HN" threads where people ask for books and resources, with all their comments.
2. Split the comments into chunks and tag the books, courses, videos and papers mentioned in them.
3. Embed the chunks and store them in a small on-disk index (vectors + BM25).
4. For a topic, fetch the closest comments (dense + BM25, merged with reciprocal rank fusion) and ask an LLM to give recommendations with citations.
5. Use it from the command line, or from a small web UI and API (`hnrag serve`).
6. Check the quality of both retrieval and the generated answers with `hnrag eval`.

## Results

First eval on the sample data (40 threads, 12 test topics, local `qwen2.5:7b`, deterministic metrics only):

| | Hybrid (default) | Dense only | BM25 only |
|---|:---:|:---:|:---:|
| Topics with at least one expected book retrieved | **11 / 12** | 10 / 12 | 10 / 12 |
| Expected books found in the top 8 comments | **44%** | 40% | 40% |
| Recommendations backed by a cited comment | 83% | **89%** | 86% |
| Expected books in the final answer | **44%** | 35% | 40% |

Hybrid retrieval gives the best coverage, so it stays the default. The weak spots are recall and the "startups" topic, which the sample data barely covers. The full breakdown, per-topic scores and notes are in [evals/sample_report](evals/sample_report/).

## Docs

Detailed notes for each stage are in the [docs](docs/) folder:

0. [Architecture](docs/00-architecture.md)
1. [Data collection](docs/01_data_collection.md)
2. [Chunking, resource extraction and indexing](docs/02-chunking-and-indexing.md)
3. [Retrieval](docs/03-retrieval.md)
4. [Generation](docs/04-generation.md)
5. [Web UI and API](docs/05-ui-and-api.md)
6. [Evaluation](docs/06-evaluation.md), with results from a real run in [evals/sample_report](evals/sample_report/)

## Defaults

Everything runs locally by default, and you can change any of it in `.env`.

| Piece | Default | Other options |
|---|---|---|
| Data source | HN Algolia API, "Ask HN" threads asking for books/resources, all comments | – |
| Data mode | `sample` (40 largest threads) | `full` (every matching thread) |
| Embeddings | `BAAI/bge-small-en-v1.5` via sentence-transformers (uses Apple GPU/MPS) | Ollama `nomic-embed-text`, OpenAI `text-embedding-3-small`, offline `tfidf` |
| Vector store | numpy matrix + BM25 (`rank-bm25`) on disk | FAISS/LanceDB later, if the data grows too big |
| Retrieval | hybrid dense + BM25, reciprocal rank fusion, top 8 | `dense`, `bm25` |
| Generator LLM | Ollama `qwen2.5:7b` | Claude (Anthropic), OpenAI, Gemini, or `none` (extractive, no LLM) |
| Ragas judge | same as the generator | Ollama, OpenAI, Claude or Gemini; a hosted model gives steadier scores |
| UI | FastAPI + one HTML page, no build step | – |

## Quick start

I use a MacBook (Apple Silicon), so these steps are for that. Linux should be almost the same.

```bash
git clone https://github.com/msmidhunms/hn-rag-recommender.git
cd hn-rag-recommender
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
cp .env.example .env                 # change providers / keys if you want

# local LLM (the default generator)
brew install ollama && ollama serve &   # or just open the Ollama app
ollama pull qwen2.5:7b

hnrag -v ingest            # Stage 1: download the sample (takes a few minutes)
hnrag -v index             # Stage 2: chunk + embed (downloads bge-small once, around 130 MB)
hnrag search "compilers"   # Stages 3-4 in the terminal
hnrag serve                # Stage 5: open http://127.0.0.1:8000
hnrag eval --no-ragas      # Stage 6, free and fast
hnrag eval --judge-provider openai      # Stage 6 with Ragas, OpenAI judge (needs OPENAI_API_KEY)
hnrag eval --judge-provider anthropic   # same, Claude judge (needs ANTHROPIC_API_KEY)
hnrag eval --judge-provider gemini      # same, Gemini judge (needs GEMINI_API_KEY)
```

Don't have Ollama or any API keys? Set `HNRAG_LLM_PROVIDER=none` and it will use the extractive generator instead of an LLM.

Just want to see the UI without any network? Run `make demo`. It uses the synthetic test data, the tfidf embedder and no LLM.

## Sample data vs full data

Use the sample for development and evals, and the full data on a server.

```bash
hnrag ingest --mode sample   # default: small and reproducible, used by evals
hnrag ingest --mode full     # everything; goes year by year to get past Algolia's 1,000-hit limit
HNRAG_DATA_MODE=full hnrag index && HNRAG_DATA_MODE=full hnrag serve --host 0.0.0.0
```

Each mode has its own folder (`data/sample/`, `data/full/`), and every command reads `HNRAG_DATA_MODE`, so switching is just one setting. Downloads are cached per thread, so if it stops in between, it will continue from where it left off. The `data/` folder is never committed. On a server, keep `data/full/` on a persistent volume.

You can also add threads for specific topics with `--topic`, for example: `hnrag ingest --topic rust --topic "machine learning"`.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `HNRAG_DATA_MODE` | `sample` | `sample` or `full` |
| `HNRAG_DATA_DIR` | `data` | data root folder |
| `HNRAG_SAMPLE_STORIES` | `40` | threads kept in sample mode |
| `HNRAG_MIN_COMMENTS` | `20` | threads with fewer comments are skipped |
| `HNRAG_EMBEDDING_BACKEND` | `sentence-transformers` | `sentence-transformers`, `ollama`, `openai`, `tfidf` |
| `HNRAG_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | model for that backend |
| `HNRAG_TOP_K` | `8` | number of comments given to the generator |
| `HNRAG_LLM_PROVIDER` | `ollama` | `ollama`, `anthropic` (Claude), `openai`, `gemini`, `none` |
| `HNRAG_LLM_MODEL` | depends on provider | e.g. `qwen2.5:7b`, `claude-opus-5-5`, `gpt-4o-mini`, `gemini-3.8-flash` |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY` | – | only for those providers; read from the environment, never stored in the repo |
| `HNRAG_JUDGE_PROVIDER`, `HNRAG_JUDGE_MODEL` | same as generator | Ragas judge |

## Project layout

```
src/hnrag/
  config.py       settings from env
  ingest.py       Stage 1  HN Algolia download (sample/full)
  text.py         HTML → text, keeping links, anchor text, italics
  chunking.py     Stage 2  comment chunks with thread title
  resources.py    Stage 2  book/course/video/paper tagging
  embeddings.py   Stage 2  sentence-transformers | ollama | openai | tfidf
  index.py        Stage 2  numpy vectors + BM25 on disk
  retrieve.py     Stage 3  hybrid RRF retrieval
  llm.py          Stage 4  Ollama / Anthropic / OpenAI / Gemini over HTTP
  generate.py     Stage 4  cited JSON generation, validation, extractive fallback
  pipeline.py     retrieve → generate → enrich
  api.py          Stage 5  FastAPI
  static/         Stage 5  UI (index.html, styles.css, app.js)
  evaluation.py   Stage 6  deterministic + Ragas metrics, reports
  cli.py          the `hnrag` command
evals/testset.jsonl        12 topics with reference answers and resources
evals/sample_report/       first real eval run, with a readable summary
evals/example_report/      report format only (synthetic data, no Ragas)
tests/                     offline tests on a synthetic fixture
docs/                      one document per stage
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests run fully offline, so no API keys, internet or model downloads are needed. They use `tests/fixtures/synthetic_hn.json`, a small hand-written fixture in the same shape as the Algolia API (it is not real HN data), along with the tfidf embedder and the extractive generator.

The Ragas path is tested end to end with a stub judge, but that test runs only when Ragas is installed (`pip install -e ".[all]"`). Otherwise it is skipped.

The same tests run on GitHub Actions for every push and pull request.

## Status

Working end to end on the sample data with a local embedder and a local LLM (see the screenshot and [Results](#results) above). Not done yet: a Ragas run with an LLM judge, and a run on the full data.

## Data

All data comes from Hacker News. Credit for the recommendations goes to the HN community. This project only collects and organises them.

## License

MIT. Please see [LICENSE](LICENSE) for details.
