"""HTML cleaning for Hacker News comment bodies.

HN (and the Algolia API) return comment text as light HTML: <p>, <a href>,
<i>, <pre><code>, and HTML entities. We turn it into plain text but keep two
signals that matter for recommending resources:

* links  – the hrefs people pasted (course pages, book pages, videos)
* emphasis – text in <i>…</i>, which HN users often use for book titles
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser


@dataclass
class CleanText:
    text: str
    links: list[str] = field(default_factory=list)
    emphasis: list[str] = field(default_factory=list)


class _HNParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.links: list[str] = []
        self.emphasis: list[str] = []
        self._in_i = 0
        self._i_buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            self.parts.append("\n\n")
        elif tag == "br":
            self.parts.append("\n")
        elif tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)
        elif tag in ("i", "em"):
            self._in_i += 1
            self._i_buf = []
        elif tag == "pre":
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("i", "em") and self._in_i:
            self._in_i -= 1
            phrase = "".join(self._i_buf).strip()
            if phrase:
                self.emphasis.append(phrase)
        elif tag == "pre":
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)
        if self._in_i:
            self._i_buf.append(data)


_WS = re.compile(r"[ \t]+")
_MANY_NL = re.compile(r"\n{3,}")


def clean_html(raw: str | None) -> CleanText:
    """Convert HN comment HTML to plain text, keeping links and italic phrases."""
    if not raw:
        return CleanText(text="")
    parser = _HNParser()
    parser.feed(raw)
    parser.close()
    text = html.unescape("".join(parser.parts))
    text = _WS.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = _MANY_NL.sub("\n\n", text).strip()
    # de-duplicate while keeping order
    links = list(dict.fromkeys(parser.links))
    emphasis = list(dict.fromkeys(parser.emphasis))
    return CleanText(text=text, links=links, emphasis=emphasis)