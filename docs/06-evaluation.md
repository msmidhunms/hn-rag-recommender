# Stage 6 — Evaluation (deterministic metrics + Ragas)

Code: [`src/hnrag/evaluation.py`](../src/hnrag/evaluation.py), test set [`evals/testset.jsonl`](../evals/testset.jsonl)
Command: `hnrag eval [--no-ragas] [--retrievers hybrid,dense,bm25] [--judge-provider openai] [--limit 5]`

A recommender has two places to fail: it can **retrieve** the wrong comments,
or it can **generate** a list that the comments do not support. The eval
scores each separately, in two layers.

## Layer 1: deterministic metrics (no LLM, runs in seconds)

These use the reference resources in the test set and plain string matching
(normalised titles and aliases, e.g. "SICP" for *Structure and Interpretation
of Computer Programs*).

| Stage | Metric | Meaning |
|---|---|---|
| Retrieval | `resource_hit@k` | 1 if any reference resource is named in the top-k comments |
| Retrieval | `resource_recall@k` | share of reference resources named in the top-k comments |
| Retrieval | `resource_mrr` | 1 / rank of the first comment that names a reference resource |
| Generation | `grounded_rate` | share of recommendations whose title appears in a comment they cite |
| Generation | `reference_coverage` | share of reference resources that made it into the recommendations |
| Generation | `n_recommendations` | how many items were returned |

They are computed for **every retriever mode** (hybrid, dense, BM25), so the
report shows what fusion buys you. They cost nothing, so run them after every
change.

## Layer 2: Ragas (LLM as judge)

Ragas 0.4's `ragas.metrics.collections` API, each metric scored per question
with `await metric.ascore(...)`:

| Stage | Ragas metric | Inputs | Question it answers |
|---|---|---|---|
| Retrieval | `ContextPrecisionWithReference` → `context_precision` | question, reference, contexts | Are the comments that matter ranked above the ones that don't? |
| Retrieval | `ContextRecall` → `context_recall` | question, contexts, reference | Is every claim in the reference answer supported by some retrieved comment? |
| Generation | `Faithfulness` → `faithfulness` | question, answer, contexts | Is every claim in our answer supported by the retrieved comments? (catches recommending from the model's own memory) |
| Generation | `AnswerRelevancy` → `answer_relevancy` | question, answer (+ embeddings) | Does the answer address the topic asked? |

- The Ragas `user_input` is the topic phrased as a question: "What books and
  learning resources do people recommend for *{topic}*?"
- The `response` is the pipeline's plain-text `answer` (summary + numbered
  list, see stage 4).
- Ragas runs on one retriever mode (`--ragas-retriever`, default `hybrid`),
  because each question costs roughly 10–20 judge calls.
- A failed judge call is logged and recorded as empty for that metric, so one
  timeout does not lose the whole run.
- Ragas' anonymous usage analytics are switched off (`RAGAS_DO_NOT_TRACK=true`).

### Choosing the judge

`HNRAG_JUDGE_PROVIDER` / `HNRAG_JUDGE_MODEL` (or `--judge-provider`,
`--judge-model`); by default the judge is the generator's provider and model.

| Judge | LLM | Embeddings for answer relevancy |
|---|---|---|
| `openai` | `gpt-4o-mini` by default | `text-embedding-3-small` |
| `ollama` | your Ollama model via its OpenAI-compatible endpoint | `nomic-embed-text` via Ollama (`ollama pull nomic-embed-text`) |
| `anthropic` | `claude-opus-5-5` by default | local `BAAI/bge-small-en-v1.5` (sentence-transformers) |
| `gemini` | `gemini-3.8-flash` by default, via Google's OpenAI-compatible endpoint | `gemini-embedding-001` |

A 7B local judge works but is noisy, and it sometimes fails Ragas' structured
outputs; use `--concurrency 1` with Ollama. For numbers you will compare
across changes, use a stronger hosted judge and keep it fixed.

## The test set

`evals/testset.jsonl`, 12 topics (distributed systems, compilers, machine
learning, Rust, statistics, operating systems, databases, functional
programming, linear algebra, networking, startups, algorithms). Each line:

```json
{"id": "q01", "user_input": "distributed systems",
 "reference": "Commenters most often recommend Designing Data-Intensive Applications …",
 "reference_resources": [{"title": "Designing Data-Intensive Applications", "aliases": ["DDIA"]}, …]}
```

The references were written by hand from resources widely known to be
recommended for each topic. They are a starting point, not ground truth for
your corpus: a resource that no comment in the *sample* mentions can never be
retrieved, which caps recall. After downloading the real sample, read a few
retrieved threads per topic and edit the references to match what HN actually
says. Add topics by appending lines.

## Output

```
evals/reports/<timestamp>/
  report.md       tables: retrieval and generation metrics per retriever mode, per-question scores
  summary.json    the same numbers, machine-readable
  scores.csv      one row per (question, retriever mode)
  records.jsonl   everything: contexts, answer, recommendations, every score
```

`evals/example_report/` shows the format, produced on the synthetic fixture
without Ragas (its numbers say nothing about quality).

## Typical runs

```bash
hnrag eval --no-ragas                                  # free, seconds: compare retrievers
hnrag eval --judge-provider openai --limit 3           # quick Ragas smoke test
hnrag eval --judge-provider openai                     # full run, report in evals/reports/
hnrag eval --generator extractive --no-ragas           # baseline without an LLM generator
HNRAG_LLM_PROVIDER=ollama hnrag eval --judge-provider ollama --concurrency 1   # fully local
```

## How the eval itself was tested

`tests/test_evaluation.py` runs the whole eval on the synthetic fixture with a
stub Ragas judge (an `InstructorBaseRagasLLM` that fills each response model
with defaults). That proves the wiring into Ragas 0.4 (metric signatures, async
scoring, report writing), not judge quality. `tests/test_llm.py` checks that the
Gemini and Anthropic judges build without network calls.