import json

from hnrag.ingest import flatten_thread, load_documents, run_ingest
from hnrag.text import clean_html


def test_clean_html_keeps_links_and_italics():
    c = clean_html('<p>Read <i>SICP</i> &amp; see <a href="https://x.org/a">this</a></p><p>Second</p>')
    assert "SICP" in c.text and "&amp;" not in c.text
    assert c.links == ["https://x.org/a"]
    assert c.emphasis == ["SICP"]
    assert "\n\nSecond" in c.text


def test_flatten_thread_walks_nested_replies(fixture_data):
    item = next(iter(fixture_data["items"].values()))
    docs = flatten_thread(item)
    kinds = {d["kind"] for d in docs}
    assert kinds == {"story", "comment"}
    assert any(d["depth"] == 2 for d in docs), "nested reply should be kept"
    assert all(d["url"].startswith("https://news.ycombinator.com/item?id=") for d in docs)


def test_run_ingest_writes_outputs(settings, fake_fetch):
    stats = run_ingest(settings, fetch=fake_fetch, workers=1)
    assert stats.stories == 5
    assert stats.comments > 20
    docs = load_documents(settings)
    assert len(docs) == stats.documents
    manifest = json.loads((settings.raw_dir / "manifest.json").read_text())
    assert manifest["mode"] == "sample"
    # second run is served from the cache
    stats2 = run_ingest(settings, fetch=fake_fetch, workers=1)
    assert stats2.skipped_cached == 5


def test_sample_mode_caps_story_count(settings, fake_fetch):
    settings.sample_stories = 2
    stats = run_ingest(settings, fetch=fake_fetch, workers=1)
    assert stats.stories == 2