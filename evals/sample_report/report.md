# Evaluation report

- Created: 2026-12-17T00:41:17
- Data: `sample` (11620 chunks), embedder `sentence-transformers:BAAI/bge-small-en-v1.5`
- Generator: `ollama:qwen2.5:7b` · Ragas judge: `not run`
- Questions: 12 · top_k: 8 · took 1087.4 s

## Retrieval

| metric | hybrid | dense | bm25 |
|---|---|---|---|
| resource_hit@k | 0.917 | 0.833 | 0.833 |
| resource_recall@k | 0.438 | 0.396 | 0.396 |
| resource_mrr | 0.729 | 0.736 | 0.536 |
| context_precision | – | – | – |
| context_recall | – | – | – |

## Generation

| metric | hybrid | dense | bm25 |
|---|---|---|---|
| faithfulness | – | – | – |
| answer_relevancy | – | – | – |
| grounded_rate | 0.829 | 0.889 | 0.858 |
| reference_coverage | 0.438 | 0.354 | 0.396 |
| n_recommendations | 5.667 | 5.583 | 5.833 |

## Per question (hybrid)

| id | topic | hit | recall | mrr | ctx prec | ctx rec | faithful | relevancy | grounded | coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| q01 | distributed systems | 1.000 | 0.500 | 1.000 | – | – | – | – | 0.750 | 0.500 |
| q02 | compilers | 1.000 | 0.750 | 0.500 | – | – | – | – | 0.833 | 0.500 |
| q03 | machine learning | 1.000 | 0.250 | 0.500 | – | – | – | – | 1.000 | 0.500 |
| q04 | rust | 1.000 | 0.250 | 1.000 | – | – | – | – | 1.000 | 0.250 |
| q05 | statistics | 1.000 | 0.250 | 1.000 | – | – | – | – | 1.000 | 0.250 |
| q06 | operating systems | 1.000 | 0.500 | 1.000 | – | – | – | – | 1.000 | 0.500 |
| q07 | databases | 1.000 | 0.500 | 0.500 | – | – | – | – | 0.800 | 0.250 |
| q08 | functional programming | 1.000 | 0.250 | 0.250 | – | – | – | – | 0.500 | 0.250 |
| q09 | linear algebra | 1.000 | 0.750 | 1.000 | – | – | – | – | 0.667 | 0.750 |
| q10 | computer networking | 1.000 | 0.500 | 1.000 | – | – | – | – | 1.000 | 0.500 |
| q11 | startups | 0.000 | 0.000 | 0.000 | – | – | – | – | 0.400 | 0.250 |
| q12 | algorithms | 1.000 | 0.750 | 1.000 | – | – | – | – | 1.000 | 0.750 |

Metric definitions: docs/06-evaluation.md
