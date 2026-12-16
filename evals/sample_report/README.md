# Sample eval report (real HN data)

This is the first real run of `hnrag eval --no-ragas`. It used the sample data (40 HN threads, 11,620 comment chunks), the `BAAI/bge-small-en-v1.5` embedder and `qwen2.5:7b` running locally on Ollama. It covers 12 topics from [`evals/testset.jsonl`](../testset.jsonl), each run with all 3 retrievers. The full run took about 18 minutes on a MacBook.

Only the deterministic metrics were run here; Ragas (LLM-as-judge) scores are not part of this report. Metric definitions are in [docs/06-evaluation.md](../../docs/06-evaluation.md).

## Summary

| | Hybrid (default) | Dense only | BM25 only |
|---|:---:|:---:|:---:|
| **Topics with at least one expected book in the top 8 comments** (hit@k) | **11 / 12** (92%) | 10 / 12 (83%) | 10 / 12 (83%) |
| **Expected books found in the top 8 comments** (recall@k) | **44%** | 40% | 40% |
| **How early the first useful comment shows up** (MRR) | 0.73 | **0.74** | 0.54 |
| **Recommendations backed by a cited comment** (grounded rate) | 83% | **89%** | 86% |
| **Expected books that made it into the final answer** (coverage) | **44%** | 35% | 40% |
| Recommendations per answer | 5.7 | 5.6 | 5.8 |

## What this tells me

- **Hybrid is the right default.** It finds something relevant for more topics than either retriever alone, and it gets the most expected books into the final answer.
- **Dense search is doing most of the ranking work.** Hybrid and dense have almost the same MRR (about 0.73), so the first useful comment is usually at rank 1 or 2. BM25 alone is clearly weaker on ranking (0.54).
- **Recall is the weak spot.** Only about 4 in 10 expected books show up in the 8 retrieved comments. Retrieving more comments (`-k`) or using the full data should help here.
- **Grounding is good but not perfect.** Around 1 in 6 recommendations could not be matched to the comment it cites. Some of these are the model adding books from its own memory, and some are just title spelling differences, since the check is plain string matching. A Ragas faithfulness run would separate the two.

## Per topic (hybrid)

| Topic | Hit | Recall | MRR | Grounded | Coverage |
|---|:---:|:---:|:---:|:---:|:---:|
| distributed systems | ✓ | 2 / 4 | 1.00 | 75% | 50% |
| compilers | ✓ | 3 / 4 | 0.50 | 83% | 50% |
| machine learning | ✓ | 1 / 4 | 0.50 | 100% | 50% |
| rust | ✓ | 1 / 4 | 1.00 | 100% | 25% |
| statistics | ✓ | 1 / 4 | 1.00 | 100% | 25% |
| operating systems | ✓ | 2 / 4 | 1.00 | 100% | 50% |
| databases | ✓ | 2 / 4 | 0.50 | 80% | 25% |
| functional programming | ✓ | 1 / 4 | 0.25 | 50% | 25% |
| linear algebra | ✓ | 3 / 4 | 1.00 | 67% | 75% |
| computer networking | ✓ | 2 / 4 | 1.00 | 100% | 50% |
| **startups** | **✗** | **0 / 4** | **0.00** | **40%** | **25%** |
| algorithms | ✓ | 3 / 4 | 1.00 | 100% | 75% |

Things to look at next:

- **startups** is the only complete miss: none of *The Lean Startup*, *Zero to One*, *The Mom Test* or *The Hard Thing About Hard Things* came up in the retrieved comments. The 40-thread sample probably has no thread about startup books, so this should improve with `--topic startups` or the full data.
- **functional programming** finds the right area but late (MRR 0.25), and only half its recommendations are grounded.

## Files

| File | What it has |
|---|---|
| [report.md](report.md) | the report exactly as `hnrag eval` wrote it |
| [summary.json](summary.json) | averages per retriever |
| [scores.csv](scores.csv) | one row per topic and retriever |
| [records.jsonl](records.jsonl) | every question with its retrieved comments and generated answer (comment text is from Hacker News) |
