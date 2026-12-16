# Evaluation report

- Created: 2026-12-16T13:49:41
- Data: `sample` (24 chunks), embedder `tfidf-lsa`
- Generator: `extractive` · Ragas judge: `not run`
- Questions: 12 · top_k: 8 · took 0.9 s

## Retrieval

| metric | hybrid | dense | bm25 |
|---|---|---|---|
| resource_hit@k | 0.583 | 0.583 | 0.583 |
| resource_recall@k | 0.354 | 0.354 | 0.354 |
| resource_mrr | 0.500 | 0.500 | 0.500 |
| context_precision | – | – | – |
| context_recall | – | – | – |

## Generation

| metric | hybrid | dense | bm25 |
|---|---|---|---|
| faithfulness | – | – | – |
| answer_relevancy | – | – | – |
| grounded_rate | 1.000 | 1.000 | 0.667 |
| reference_coverage | 0.292 | 0.292 | 0.292 |
| n_recommendations | 6.000 | 6.000 | 1.833 |

## Per question (hybrid)

| id | topic | hit | recall | mrr | ctx prec | ctx rec | faithful | relevancy | grounded | coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| q01 | distributed systems | 1.000 | 0.750 | 1.000 | – | – | – | – | 1.000 | 0.750 |
| q02 | compilers | 1.000 | 0.500 | 0.500 | – | – | – | – | 1.000 | 0.500 |
| q03 | machine learning | 1.000 | 0.750 | 0.500 | – | – | – | – | 1.000 | 0.750 |
| q04 | rust | 1.000 | 1.000 | 1.000 | – | – | – | – | 1.000 | 0.750 |
| q05 | statistics | 1.000 | 0.750 | 1.000 | – | – | – | – | 1.000 | 0.750 |
| q06 | operating systems | 1.000 | 0.250 | 1.000 | – | – | – | – | 1.000 | 0.000 |
| q07 | databases | 0.000 | 0.000 | 0.000 | – | – | – | – | 1.000 | 0.000 |
| q08 | functional programming | 0.000 | 0.000 | 0.000 | – | – | – | – | 1.000 | 0.000 |
| q09 | linear algebra | 0.000 | 0.000 | 0.000 | – | – | – | – | 1.000 | 0.000 |
| q10 | computer networking | 0.000 | 0.000 | 0.000 | – | – | – | – | 1.000 | 0.000 |
| q11 | startups | 0.000 | 0.000 | 0.000 | – | – | – | – | 1.000 | 0.000 |
| q12 | algorithms | 1.000 | 0.250 | 1.000 | – | – | – | – | 1.000 | 0.000 |

Metric definitions: docs/06-evaluation.md