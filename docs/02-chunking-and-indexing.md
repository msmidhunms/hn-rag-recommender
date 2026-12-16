# Stage 2 — Chunking, resource extraction and indexing

Code: [`chunking.py`](../src/hnrag/chunking.py), [`resources.py`](../src/hnrag/resources.py),
[`embeddings.py`](../src/hnrag/embeddings.py), [`index.py`](../src/hnrag/index.py)
Command: `hnrag index [--mode sample|full] [--embedding-backend tfidf]`

## Chunking

The natural unit on HN is **one comment**: most are a paragraph or two and make
one point ("Start with DDIA, then read the Raft paper"). So:

- A comment shorter than `HNRAG_CHUNK_CHARS` (default 1,200 characters) is one chunk.
- A longer comment (a whole reading list) is split on paragraph boundaries and
  packed up to that size, with one paragraph of overlap, so a title and the
  sentence explaining it are not cut apart.
- Very short comments ("+1", "this!") that name no resource are dropped.

Every chunk keeps an `embed_text` = thread title + comment text. That is what
gets embedded and BM25-indexed. A one-line comment such as "SICP, no question"
means nothing alone; with its thread title ("Ask HN: Best book on functional
programming?") it becomes findable for "functional programming".

## Resource extraction

[`resources.py`](../src/hnrag/resources.py) tags each chunk with the resources it
mentions, using cheap heuristics (no LLM):

| Signal | Example | Becomes |
|---|---|---|
| Link, classified by domain | `coursera.org/…` | `course`; youtube → `video`; arxiv → `paper`; github → `repo`; oreilly/manning/nostarch → `book`; anything else → `article` |
| Link anchor text | `<a href=…>compilers playlist</a>` | the resource's title |
| Italic phrase | `<i>Crafting Interpreters</i>` | `book` (or course/video if the phrase says so) |
| Quoted Title Case phrase | `"Think Stats"` | `book` |
| "Title by Author" | `Rust for Rustaceans by Jon Gjengset` | `book` with author |

Titles are normalised (`normalize_title`: lower case, drop leading "the/a/an",
punctuation and "(2nd ed)") so the same book mentioned in ten comments counts
as one resource with ten mentions. These tags power three things later: the
"mentioned in N comments" counts in the UI, a small ranking boost for chunks
that name a resource, and the offline extractive generator.

The heuristics miss things (an unquoted, un-italicised title in plain prose) and
occasionally catch a non-resource. The LLM generator reads the raw comment
text, so it can still recommend what the tagger missed.

## Embeddings

| `HNRAG_EMBEDDING_BACKEND` | Default model | Notes |
|---|---|---|
| `sentence-transformers` (default) | `BAAI/bge-small-en-v1.5` (384-d) | Local. Uses the M-series GPU (MPS) automatically. ~130 MB download on first run. Queries get bge's retrieval instruction prefix. |
| `ollama` | `nomic-embed-text` | Local via Ollama (`ollama pull nomic-embed-text`). Adds nomic's `search_document:` / `search_query:` prefixes. |
| `openai` | `text-embedding-3-small` | Needs `OPENAI_API_KEY`. |
| `tfidf` | TF-IDF + SVD (LSA), up to 256-d | No download, runs anywhere. Used by tests and CI. Clearly weaker. |

All vectors are L2-normalised, so cosine similarity is a dot product.

## The index on disk

```
data/<mode>/index/chunks.jsonl     chunk text + metadata + resources
data/<mode>/index/embeddings.npy   float32 matrix, row i = chunk i
data/<mode>/index/meta.json        embedder, dimension, counts, build time
data/<mode>/index/tfidf.pkl        tfidf backend only
```

Dense search is an exact numpy dot product. That is simple to read, has no
extra service, and handles a full HN download (low hundreds of thousands of
chunks) in milliseconds per query on a laptop. BM25 (`rank-bm25`) is rebuilt in
memory when the index loads. If the corpus grows past that, replace
`Index.dense_search` with FAISS or LanceDB; nothing else needs to change.

**Rebuild the index whenever you change the embedding backend or model**: the
stored vectors and the query embedder must come from the same model.
`meta.json` records which one built it, and the API refuses to start if they
differ.