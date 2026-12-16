"""Find resource mentions (books, courses, videos, papers, repos) in a comment.

These are cheap heuristics, not an LLM. They serve three purposes:
  1. metadata on each chunk, so the UI can show "mentioned in N comments";
  2. a small ranking boost for chunks that actually name a resource;
  3. the offline "extractive" generator, which works with no LLM at all.

Signals used, strongest first:
  * links, classified by domain (coursera.org -> course, youtube.com -> video …)
  * <i>italic</i> phrases (HN's usual way to write a book title)
  * "Quoted Title Case" phrases
  * "Some Title by Firstname Lastname"
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from urllib.parse import urlparse

TYPES = ("book", "course", "video", "paper", "article", "repo", "tool")

DOMAIN_TYPES = {
    "coursera.org": "course", "edx.org": "course", "udemy.com": "course",
    "udacity.com": "course", "course.fast.ai": "course", "ocw.mit.edu": "course",
    "pdos.csail.mit.edu": "course", "cs50.harvard.edu": "course",
    "khanacademy.org": "course", "deeplearning.ai": "course",
    "youtube.com": "video", "youtu.be": "video", "vimeo.com": "video",
    "arxiv.org": "paper", "dl.acm.org": "paper", "usenix.org": "paper",
    "research.google": "paper", "papers.nips.cc": "paper",
    "github.com": "repo", "gitlab.com": "repo",
    "amazon.com": "book", "goodreads.com": "book", "oreilly.com": "book",
    "manning.com": "book", "pragprog.com": "book", "nostarch.com": "book",
    "craftinginterpreters.com": "book", "doc.rust-lang.org": "book",
    "mitpress.mit.edu": "book", "greenteapress.com": "book",
}

COURSE_WORDS = re.compile(r"\b(course|lectures?|class|mooc|specialization|bootcamp)\b", re.I)
VIDEO_WORDS = re.compile(r"\b(youtube|video|playlist|talk|series)\b", re.I)
PAPER_WORDS = re.compile(r"\b(paper|whitepaper)\b", re.I)

_QUOTED = re.compile(r"[\"“]([A-Z][^\"”\n]{2,80})[\"”]")
# "The Pragmatic Programmer by Andrew Hunt" -> title + author
_BY = re.compile(
    r"((?:[A-Z][\w'’:+#-]*|of|the|and|for|to|in|a|an|with|on)"
    r"(?:\s+(?:[A-Z][\w'’:+#-]*|of|the|and|for|to|in|a|an|with|on)){1,9})"
    r"\s+by\s+((?:[A-Z]\.\s*)*[A-Z][\w'’-]+(?:\s+(?:(?:[A-Z]\.\s*)*[A-Z][\w'’-]+|and|&)){0,4})"
)
_STOP_TITLES = {"edit", "this", "the", "not", "very", "really", "it", "and"}


@dataclass
class Resource:
    title: str
    type: str
    author: str | None = None
    url: str | None = None

    @property
    def key(self) -> str:
        return normalize_title(self.title)

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_title(title: str) -> str:
    t = title.lower()
    t = re.sub(r"[“”\"'’`]", "", t)
    t = re.sub(r"\s*\(.*?\)\s*", " ", t)
    t = re.sub(r"^(the|a|an)\s+", "", t)
    t = re.sub(r"[^a-z0-9+#]+", " ", t)
    return t.strip()


def classify_url(url: str) -> str:
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    if host in DOMAIN_TYPES:
        return DOMAIN_TYPES[host]
    for domain, kind in DOMAIN_TYPES.items():
        if host.endswith("." + domain):
            return kind
    if url.lower().endswith(".pdf"):
        return "paper"
    return "article"


def _title_from_url(url: str, label: str | None = None) -> str:
    if label and 3 <= len(label) <= 90:
        return label
    p = urlparse(url)
    host = (p.hostname or "").removeprefix("www.")
    if host in ("youtube.com", "youtu.be", "m.youtube.com"):
        return "YouTube playlist" if "list=" in url and "watch" not in url else "YouTube video"
    path = p.path.strip("/").split("/")
    tail = next((seg for seg in reversed(path) if seg and not seg.isdigit()), "")
    tail = re.sub(r"\.(html?|pdf)$", "", tail).replace("-", " ").replace("_", " ")
    return f"{host} — {tail}" if tail and len(tail) < 60 else host


def _guess_type(title: str, context: str = "") -> str:
    if COURSE_WORDS.search(title):
        return "course"
    if VIDEO_WORDS.search(title):
        return "video"
    if PAPER_WORDS.search(title):
        return "paper"
    return "book"


def _plausible_title(t: str) -> bool:
    t = t.strip(" .,:;")
    if not (3 <= len(t) <= 90):
        return False
    if t.lower() in _STOP_TITLES:
        return False
    words = t.split()
    if len(words) > 12:
        return False
    # need at least one capitalised word (titles), or a short acronym like SICP
    return any(w[:1].isupper() for w in words)


def extract_resources(text: str, links: list[str] | None = None,
                      emphasis: list[str] | None = None,
                      link_text: dict[str, str] | None = None) -> list[Resource]:
    found: dict[str, Resource] = {}

    def add(r: Resource) -> None:
        k = r.key
        if not k:
            return
        if k in found:
            existing = found[k]
            existing.author = existing.author or r.author
            existing.url = existing.url or r.url
            if existing.type == "book" and r.type != "book" and r.url:
                existing.type = r.type
        else:
            found[k] = r

    # "Title by Author" first, so the author gets attached
    for m in _BY.finditer(text):
        title, author = m.group(1).strip(), m.group(2).strip()
        title = re.sub(r"^(?:I'd|I|Read|Try|Also|And|Then|Start with|Second)\s+", "", title)
        if _plausible_title(title):
            add(Resource(title=title.strip(" .,"), type="book", author=author.rstrip(".")))

    for phrase in emphasis or []:
        if _plausible_title(phrase):
            add(Resource(title=phrase.strip(" .,"), type=_guess_type(phrase, text)))

    for m in _QUOTED.finditer(text):
        phrase = m.group(1)
        if _plausible_title(phrase):
            add(Resource(title=phrase.strip(" .,"), type=_guess_type(phrase, text)))

    for url in links or []:
        if not url.startswith("http") or "news.ycombinator.com" in url:
            continue
        kind = classify_url(url)
        # attach the URL to an already-found title on the same domain, if any
        attached = False
        for r in found.values():
            if r.url is None and normalize_title(r.title).split()[:1] and \
                    normalize_title(r.title).split()[0] in url.lower():
                r.url, attached = url, True
                if r.type == "book" and kind in ("course", "video"):
                    r.type = kind
                break
        if not attached:
            add(Resource(title=_title_from_url(url, (link_text or {}).get(url)), type=kind, url=url))

    # merge near-duplicates where one title contains the other ("DDIA" aside)
    keys = sorted(found, key=len)
    for i, short in enumerate(keys):
        for long in keys[i + 1:]:
            if short in found and long in found and len(short) > 6 and f" {short} " in f" {long} ":
                found[long].author = found[long].author or found[short].author
                found[long].url = found[long].url or found[short].url
                del found[short]
                break
    return list(found.values())