"""Stage 2a – chunking.

Most HN comments are short (a paragraph or two), so the natural unit is one
comment = one chunk. Long comments ("here is my whole reading list…") are split
on paragraph boundaries into pieces of about HNRAG_CHUNK_CHARS characters, with
one paragraph of overlap so a title and its explanation are not separated.

Each chunk carries:
  * `text`        – what the user and the LLM see
  * `embed_text`  – thread title + text, which is what we embed and BM25-index.
                    The title gives a one-line comment ("SICP, no question")
                    its topic ("Ask HN: Best books on functional programming").
  * `resources`   – resource mentions found by `resources.extract_resources`
"""

from __future__ import annotations

from .config import Settings
from .resources import extract_resources


def split_paragraphs(text: str, max_chars: int, overlap: int = 1) -> list[str]:
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paras:
        return []
    if len(text) <= max_chars:
        return ["\n\n".join(paras)]
    chunks, current = [], []
    for p in paras:
        size = sum(len(x) + 2 for x in current) + len(p)
        if current and size > max_chars:
            chunks.append("\n\n".join(current))
            current = current[-overlap:] if overlap else []
        current.append(p)
    if current:
        last = "\n\n".join(current)
        if not chunks or last != chunks[-1]:
            chunks.append(last)
    return chunks


def chunk_documents(docs: list[dict], settings: Settings) -> list[dict]:
    chunks: list[dict] = []
    for doc in docs:
        pieces = split_paragraphs(doc["text"], settings.chunk_chars, settings.chunk_overlap_paragraphs)
        for n, piece in enumerate(pieces):
            links = [u for u in doc.get("links", []) if u in piece or len(pieces) == 1]
            emphasis = [e for e in doc.get("emphasis", []) if e in piece]
            resources = extract_resources(piece, links, emphasis, doc.get("link_text"))
            if len(piece) < settings.min_chunk_chars and not resources:
                continue  # "+1", "this", "thanks!" carry no recommendation
            chunks.append({
                "chunk_id": f"{doc['doc_id']}#{n}",
                "doc_id": doc["doc_id"],
                "item_id": doc["item_id"],
                "story_id": doc["story_id"],
                "story_title": doc["story_title"],
                "kind": doc["kind"],
                "author": doc.get("author"),
                "created_at": doc.get("created_at"),
                "url": doc["url"],
                "story_url": doc["story_url"],
                "text": piece,
                "embed_text": f"{doc['story_title']}\n{piece}",
                "resources": [r.to_dict() for r in resources],
            })
    return chunks