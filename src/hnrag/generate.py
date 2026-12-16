"""Stage 4 – generation.

Turns the retrieved comments into a short, cited list of recommendations.

Two generators share one output shape:

  LLMGenerator         prompts an LLM with numbered comments and asks for JSON.
  ExtractiveGenerator  no LLM: ranks the resources tagged in stage 2 by how
                       often and how high they appear in the retrieved chunks.

Output shape:
  {
    "summary": "2-3 sentences",
    "recommendations": [
      {"title", "author", "type", "why", "sources": [1, 3], "grounded": true}
    ]
  }

`sources` are 1-based positions in the retrieved list. `grounded` is a cheap,
non-LLM check that the title actually appears in at least one cited comment;
recommendations with no valid citation are dropped.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

from .llm import LLM, LLMError
from .resources import TYPES, normalize_title
from .retrieve import RetrievedChunk

SYSTEM_PROMPT = """You recommend books and learning resources using ONLY the Hacker News comments you are given.

Rules:
- Recommend only resources that are explicitly named in the comments. Never add resources from your own knowledge.
- Prefer resources that several comments recommend, or that a comment explains well.
- For each recommendation, cite the comment numbers that mention it in "sources".
- "why" is one or two sentences in your own words saying what commenters said about it (who it suits, what it covers, caveats). Do not invent opinions.
- "type" is one of: book, course, video, paper, article, repo, tool.
- If the comments contain nothing useful for the topic, return an empty list and say so in the summary.
- Answer with JSON only, no markdown."""

USER_TEMPLATE = """Topic: {query}

Hacker News comments:
{contexts}

Return JSON:
{{"summary": "<2-3 sentences: what HN commenters generally suggest for this topic>",
  "recommendations": [{{"title": "...", "author": "<or null>", "type": "book", "why": "...", "sources": [1]}}]}}
Give at most {n} recommendations, best first."""


def format_contexts(chunks: list[RetrievedChunk], max_chars: int = 1500) -> str:
    parts = []
    for i, rc in enumerate(chunks, 1):
        c = rc.chunk
        text = c["text"] if len(c["text"]) <= max_chars else c["text"][:max_chars] + "…"
        parts.append(f"[{i}] (thread: {c['story_title']})\n{text}")
    return "\n\n".join(parts)


def _extract_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end > start:
            return json.loads(raw[start:end + 1])
        raise


def is_grounded(title: str, cited_texts: list[str]) -> bool:
    """True if the normalised title (or most of its words) appears in a cited comment."""
    key = normalize_title(title)
    if not key:
        return False
    words = [w for w in key.split() if len(w) > 2] or key.split()
    for text in cited_texts:
        norm = " " + normalize_title(text) + " "
        if f" {key} " in norm:
            return True
        hit = sum(f" {w} " in norm for w in words)
        if words and hit / len(words) >= 0.75:
            return True
    return False


def validate(result: dict, chunks: list[RetrievedChunk], max_recs: int) -> dict:
    """Clean an LLM's output: fix types, keep valid citations, check grounding."""
    recs = []
    for r in result.get("recommendations") or []:
        if not isinstance(r, dict) or not r.get("title"):
            continue
        sources = []
        for s in r.get("sources") or []:
            try:
                n = int(s)
            except (TypeError, ValueError):
                continue
            if 1 <= n <= len(chunks) and n not in sources:
                sources.append(n)
        if not sources:
            continue  # an uncited recommendation cannot be traced to HN
        rtype = str(r.get("type") or "book").lower()
        recs.append({
            "title": str(r["title"]).strip(),
            "author": (str(r["author"]).strip() or None) if r.get("author") else None,
            "type": rtype if rtype in TYPES else "article",
            "why": str(r.get("why") or "").strip(),
            "sources": sources,
            "grounded": is_grounded(str(r["title"]), [chunks[n - 1].chunk["text"] for n in sources]),
        })
    return {"summary": str(result.get("summary") or "").strip(), "recommendations": recs[:max_recs]}


class LLMGenerator:
    def __init__(self, llm: LLM, max_recs: int = 6):
        self.llm, self.max_recs = llm, max_recs
        self.name = f"{llm.provider}:{llm.model}"

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> dict:
        if not chunks:
            return {"summary": "No Hacker News discussions matched this topic.", "recommendations": []}
        user = USER_TEMPLATE.format(query=query, contexts=format_contexts(chunks), n=self.max_recs)
        raw = self.llm.chat(SYSTEM_PROMPT, user, json_mode=True)
        try:
            parsed = _extract_json(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            raise LLMError(f"model did not return valid JSON: {raw[:200]!r}") from exc
        return validate(parsed, chunks, self.max_recs)


class ExtractiveGenerator:
    """No-LLM baseline built on the resource tags from stage 2."""

    name = "extractive"

    def __init__(self, max_recs: int = 6):
        self.max_recs = max_recs

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> dict:
        agg: dict[str, dict] = {}
        score: dict[str, float] = defaultdict(float)
        for pos, rc in enumerate(chunks, 1):
            for r in rc.chunk.get("resources", []):
                key = normalize_title(r["title"])
                if not key:
                    continue
                entry = agg.setdefault(key, {**r, "sources": [], "first_text": rc.chunk["text"]})
                entry["author"] = entry.get("author") or r.get("author")
                if pos not in entry["sources"]:
                    entry["sources"].append(pos)
                score[key] += 1.0 / pos + 0.5  # rank-weighted mention count

        ranked = sorted(agg, key=lambda k: score[k], reverse=True)[: self.max_recs]
        recs = []
        for key in ranked:
            e = agg[key]
            recs.append({
                "title": e["title"],
                "author": e.get("author"),
                "type": e.get("type", "book"),
                "why": _sentence_with(e["first_text"], e["title"]),
                "sources": e["sources"],
                "grounded": True,
                "url": e.get("url"),
            })
        threads = len({rc.chunk["story_id"] for rc in chunks})
        if recs:
            names = ", ".join(r["title"] for r in recs[:3])
            summary = (f"Across {len(chunks)} Hacker News comments in {threads} threads about "
                       f"{query}, the most mentioned resources are {names}.")
        else:
            summary = f"No specific resources were named in the Hacker News comments retrieved for {query}."
        return {"summary": summary, "recommendations": recs}


def _sentence_with(text: str, title: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    first_word = title.split()[0].lower() if title.split() else ""
    for s in sentences:
        if title.lower() in s.lower() or (first_word and first_word in s.lower()):
            return s.strip()[:280]
    return sentences[0].strip()[:280] if sentences else ""


def render_answer(result: dict) -> str:
    """Plain-text answer, used as the `response` in Ragas generator metrics."""
    lines = [result.get("summary", "")]
    for i, r in enumerate(result.get("recommendations", []), 1):
        by = f" by {r['author']}" if r.get("author") else ""
        lines.append(f"{i}. {r['title']}{by} ({r['type']}): {r.get('why', '')}")
    return "\n".join(line for line in lines if line)