from hnrag.chunking import split_paragraphs
from hnrag.embeddings import make_embedder
from hnrag.index import Index, build_index
from hnrag.resources import classify_url, extract_resources, normalize_title


def test_split_paragraphs_packs_and_overlaps():
    text = "\n\n".join(f"para {i} " + "x" * 50 for i in range(10))
    chunks = split_paragraphs(text, max_chars=200, overlap=1)
    assert len(chunks) > 1
    assert all(len(c) <= 260 for c in chunks)
    # overlap: the last paragraph of chunk n starts chunk n+1
    assert chunks[0].split("\n\n")[-1] == chunks[1].split("\n\n")[0]


def test_extract_resources_from_signals():
    text = ("Designing Data-Intensive Applications by Martin Kleppmann is great. "
            'Also "Database Internals" and the course below.')
    rs = extract_resources(text, links=["https://www.coursera.org/learn/ml"],
                           emphasis=["Designing Data-Intensive Applications"])
    by_key = {r.key: r for r in rs}
    ddia = by_key["designing data intensive applications"]
    assert ddia.author == "Martin Kleppmann" and ddia.type == "book"
    assert "database internals" in by_key
    assert any(r.type == "course" for r in rs)


def test_classify_and_normalize():
    assert classify_url("https://youtu.be/abc") == "video"
    assert classify_url("https://arxiv.org/abs/1234") == "paper"
    assert classify_url("https://foo.github.com/x") == "repo"
    assert normalize_title("The “Pragmatic” Programmer (2nd ed)") == "pragmatic programmer"


def test_build_and_load_index(ingested):
    meta = build_index(ingested)
    assert meta["chunks"] > 15
    assert meta["chunks_with_resources"] > 10
    idx = Index.load(ingested)
    assert idx.vectors.shape[0] == len(idx.chunks)
    emb = make_embedder(ingested, ingested.index_dir)
    hits = idx.dense_search(emb.embed_query("compilers and interpreters"), 3)
    assert "compilers" in idx.chunks[hits[0][0]]["story_title"].lower()
    bm = idx.bm25_search("rust", 3)
    assert "rust" in idx.chunks[bm[0][0]]["story_title"].lower()