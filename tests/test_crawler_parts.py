"""Lab 06: URL canonicalization, HTML extraction, JSONL documents."""

import json
from pathlib import Path

import pytest

from findex.corpus import iter_documents
from findex.crawler.html import parse_html
from findex.crawler.urls import canonicalize, domain_allowed, without_fragment
from findex.snippets import read_document


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("HTTP://Example.ORG/Docs", "http://example.org/Docs"),  # path keeps case
        ("http://example.org:80/a", "http://example.org/a"),
        ("https://example.org:443/a", "https://example.org/a"),
        ("http://example.org:8080/a", "http://example.org:8080/a"),
        ("http://example.org/a#section", "http://example.org/a"),
        ("http://example.org/a/", "http://example.org/a"),
        ("http://example.org", "http://example.org/"),
        ("http://example.org/?b=2&a=1", "http://example.org/?a=1&b=2"),
        ("http://example.org/a/./b/../c", "http://example.org/a/c"),
        ("http://user:pw@example.org/a", "http://example.org/a"),
        ("http://example.org/q?x=", "http://example.org/q?x="),
    ],
)
def test_canonicalize(raw: str, expected: str) -> None:
    assert canonicalize(raw) == expected


def test_same_page_different_spellings() -> None:
    spellings = [
        "HTTP://Example.ORG:80/docs/?b=2&a=1#intro",
        "http://example.org/docs?a=1&b=2",
        "http://example.org/docs/?a=1&b=2#other",
    ]
    assert len({canonicalize(s) for s in spellings}) == 1


@pytest.mark.parametrize(
    "raw", ["mailto:me@example.org", "javascript:void(0)", "ftp://x.org/f", "http://"]
)
def test_non_http_urls_are_dropped(raw: str) -> None:
    assert canonicalize(raw) is None


def test_relative_links_are_resolved() -> None:
    base = "http://example.org/docs/guide/intro.html"
    assert canonicalize("../api.html", base) == "http://example.org/docs/api.html"
    assert canonicalize("/top", base) == "http://example.org/top"
    assert canonicalize("#x", base) == "http://example.org/docs/guide/intro.html"


def test_without_fragment_keeps_the_trailing_slash() -> None:
    assert without_fragment("/docs/#top", "http://a.org/x") == "http://a.org/docs/"


def test_domain_allowlist() -> None:
    allowed = frozenset({"example.org"})
    assert domain_allowed("http://example.org/a", allowed)
    assert domain_allowed("https://docs.example.org:8443/a", allowed)
    assert not domain_allowed("http://badexample.org/a", allowed)
    assert not domain_allowed("http://other.net/a", allowed)


HTML = """<!doctype html>
<html><head><title>  Space   Shuttle </title>
<meta charset="utf-8"><style>p { color: red }</style>
<script>var hidden = "do not index me";</script></head>
<body><h1>Launch</h1><p>The shuttle &amp; the crew.</p>
<a href="/next.html">next</a> <a href="ad.html" rel="nofollow sponsored">ad</a>
<area href="map.html"><noscript>enable js</noscript>
<pre>line one
line two</pre></body></html>"""


def test_parse_html_title_text_links() -> None:
    page = parse_html(HTML)
    assert page.title == "Space Shuttle"
    assert "The shuttle & the crew." in page.text
    assert "line one\nline two" in page.text
    assert "do not index me" not in page.text and "color" not in page.text
    assert "enable js" not in page.text
    assert page.links == ["/next.html", "map.html"]  # nofollow link left out
    assert not page.noindex and not page.nofollow


def test_meta_robots_and_base() -> None:
    page = parse_html(
        '<head><base href="http://cdn.test/root/">'
        '<meta name="robots" content="noindex, nofollow"></head><body>x</body>'
    )
    assert page.noindex and page.nofollow and page.base == "http://cdn.test/root/"


def test_crawl_jsonl_is_a_corpus(tmp_path: Path) -> None:
    """iter_documents (lab 01) reads crawler output; titles come from the record."""
    out = tmp_path / "crawl.jsonl"
    records = [
        {"id": "http://a.test/", "title": "Home page", "text": "Welcome to the site"},
        {"id": "http://a.test/b", "title": "", "text": "Second page\nmore text"},
    ]
    out.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    docs = list(iter_documents(out))
    assert [d.doc_id for d in docs] == ["http://a.test/", "http://a.test/b"]
    assert docs[0].title == "Home page" and docs[1].title is None
    assert docs[1].location == f"{out}#2"
    # snippets find the text of one record again
    assert read_document(docs[1].location) == "Second page\nmore text"
    assert read_document(f"{out}#99") == ""
