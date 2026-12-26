"""Lab 06, M2: title, visible text and links of an HTML page.

Uses the standard library's html.parser (no C extension to install). It
streams through the tags once:

* <title> -> the title; <script>, <style>, <noscript>, <template>, <svg> are
  skipped; block tags (p, div, li, h1, pre, ...) become line breaks;
* <a href> and <area href> -> links, except rel="nofollow";
* <base href> changes what relative links are relative to;
* <meta name="robots" content="noindex, nofollow"> is honoured by the
  crawler: noindex = do not keep the page, nofollow = do not follow links.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser

SKIP = frozenset({"script", "style", "noscript", "template", "svg"})
BLOCK = frozenset(
    "address article aside blockquote br dd div dl dt figcaption footer form "
    "h1 h2 h3 h4 h5 h6 header hr li main nav ol p pre section table td th tr ul".split()
)


@dataclass(slots=True)
class ParsedPage:
    title: str = ""
    text: str = ""
    links: list[str] = field(default_factory=lambda: list[str]())
    base: str | None = None
    noindex: bool = False
    nofollow: bool = False


class _Extractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.page = ParsedPage()
        self.title: list[str] = []
        self.chunks: list[str] = []
        self.skip_depth = 0
        self.in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name: value or "" for name, value in attrs}
        if tag == "title":
            self.in_title = True
        elif tag in SKIP:
            self.skip_depth += 1
        elif tag in ("a", "area"):
            href = values.get("href", "").strip()
            if href and "nofollow" not in values.get("rel", "").lower():
                self.page.links.append(href)
        if tag == "base" and values.get("href") and self.page.base is None:
            self.page.base = values["href"]
        elif tag == "meta" and values.get("name", "").lower() == "robots":
            content = values.get("content", "").lower()
            self.page.noindex |= "noindex" in content or "none" in content
            self.page.nofollow |= "nofollow" in content or "none" in content
        if tag in BLOCK:
            self.chunks.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # <br/>, <meta .../>: a start tag that is also its own end tag
        if tag in SKIP:
            return
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False
        elif tag in SKIP and self.skip_depth:
            self.skip_depth -= 1
        if tag in BLOCK:
            self.chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title.append(data)
        elif not self.skip_depth:
            self.chunks.append(data)


def parse_html(html: str) -> ParsedPage:
    parser = _Extractor()
    parser.feed(html)
    parser.close()
    page = parser.page
    page.title = " ".join("".join(parser.title).split())
    lines = (" ".join(line.split()) for line in "".join(parser.chunks).splitlines())
    page.text = "\n".join(line for line in lines if line)
    return page
