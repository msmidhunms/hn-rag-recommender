# Stage 3 — Retrieval

Code: [`src/hnrag/retrieve.py`](../src/hnrag/retrieve.py)
Command: `hnrag search "distributed systems" [--retriever hybrid|dense|bm25] [-k 8] [--no-generate]`

## Hybrid search

```
query ──┬─► dense:  embed("books, courses and resources to learn about <q>") · top 50 ─┐
        └─► BM25:   tokenize(<q>) over thread title + comment     · top 50 ──────────┤
                                                                                     ▼
                            Reciprocal Rank Fusion  score = Σ 1/(60 + rank)
                                                                                     ▼
                             ×1.15 if the chunk names a resource (stage 2 tags)
                                                                                     ▼
                         ≤ 3 chunks per thread  ─►  top k (default 8)
```

Why each piece is there:

- **Dense + BM25.** Topic names are often rare tokens ("Rust", "Raft", "TLA+")
  that BM25 matches exactly and a small embedding model blurs together. Vague
  queries ("how computers work from first principles") need semantics. Using
  both covers both.
- **Query rephrasing for the dense side.** The corpus is people recommending
  resources, so phrasing the query as a request for resources moves it closer
  to the comments that answer it. BM25 gets the raw topic, because the extra
  words would only add noise to keyword matching.
- **Reciprocal Rank Fusion (RRF)** combines the two ranked lists without having
  to make cosine scores and BM25 scores comparable. `rrf_k = 60` is the value
  from the original RRF paper and rarely needs tuning.
- **Resource boost.** Between two equally relevant comments, the one that names
  a book or course is more useful to a recommender than "I agree with the above".
- **Per-thread cap.** One 900-comment thread about "the best programming books"
  would otherwise fill every slot for many queries. The cap keeps results
  coming from several discussions.

## Knobs

| Setting | Default | Effect |
|---|---|---|
| `HNRAG_TOP_K` | 8 | chunks handed to the generator |
| `Settings.candidates` | 50 | depth of each retriever before fusion |
| `Settings.rrf_k` | 60 | RRF damping |
| `Settings.max_chunks_per_thread` | 3 | thread diversity |
| `RESOURCE_BOOST` | 1.15 | weight for chunks that name a resource |

`--retriever dense` and `--retriever bm25` switch the fusion off, which is how
the eval report (stage 6) compares the three modes.

## Output

Each result is a `RetrievedChunk` with the chunk, its fused score, its final
rank, and the rank it had in each retriever (`dense_rank`, `bm25_rank`), which
the UI shows in the source panel and which helps debug a bad result.