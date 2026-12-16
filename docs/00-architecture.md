# Architecture overview

```
                    ┌────────────────────── offline (batch) ──────────────────────┐
 HN Algolia API ──► │ 1 ingest ─► documents.jsonl ─► 2 chunk + tag ─► embed ─► index │
                    └──────────────────────────────────────────────────────────────┘
                                                                          │
                    ┌────────────────────── online (per query) ──────────▼─────────┐
  user topic ─────► │ 3 retrieve (dense + BM25, RRF) ─► 4 generate (LLM, cited) ─► │ ─► 5 UI / API
                    └──────────────────────────────────────────────────────────────┘
                                                                          │
                    ┌────────────────────── evaluation ──────────────────▼─────────┐
  testset.jsonl ──► │ 6 deterministic metrics (all retrievers) + Ragas judge       │ ─► report.md
                    └──────────────────────────────────────────────────────────────┘
```

| # | Stage | Module | Doc |
|---|---|---|---|
| 1 | Data collection (sample / full) | `ingest.py`, `text.py` | [01](01-data-collection.md) |
| 2 | Chunking, resource tagging, embeddings, index | `chunking.py`, `resources.py`, `embeddings.py`, `index.py` | [02](02-chunking-and-indexing.md) |
| 3 | Hybrid retrieval | `retrieve.py` | [03](03-retrieval.md) |
| 4 | Cited generation (LLM or extractive) | `generate.py`, `llm.py`, `pipeline.py` | [04](04-generation.md) |
| 5 | API and web UI | `api.py`, `static/` | [05](05-ui-and-api.md) |
| 6 | Evaluation | `evaluation.py`, `evals/testset.jsonl` | [06](06-evaluation.md) |

## Design choices in one place

- **Corpus = Ask HN comments.** Recommendations live in comments under threads
  that ask for resources; the thread title gives each short comment its topic.
- **Everything local by default.** bge-small embeddings on the M-series GPU,
  Ollama for generation, numpy + BM25 for the index. Hosted providers are a
  setting away. No vector database to run.
- **Hybrid retrieval with RRF.** Exact topic tokens and semantics both matter;
  RRF fuses them without score calibration.
- **Citations are mandatory and checked.** Each recommendation must cite the
  comments it came from; uncited items are dropped and a string check marks
  whether the title really appears there.
- **A no-LLM path everywhere.** Extractive generator, tfidf embedder and the
  deterministic metrics let the whole system run, be tested and be evaluated
  with no model or key; the LLM layers improve on that baseline and the eval
  shows by how much.
- **Sample vs full is one setting.** `HNRAG_DATA_MODE` selects the data folder
  for every stage, so dev/eval data and production data never mix.