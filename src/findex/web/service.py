"""What the routes do, without any web framework.

Plain functions over the Index of labs 02 and 03 and the search modes of lab 08,
returning plain dataclasses, so the JSON routes and the HTML pages share one
implementation and it can be tested without HTTP.
"""

import itertools
import math
import re
import textwrap
import time
from dataclasses import dataclass
from pathlib import PurePosixPath

from findex.index import Index
from findex.posts import body_start, split_post
from findex.query import QuerySyntaxError, parse
from findex.rank import ScorerName, get_scorer
from findex.semantic.modes import Hit as Found
from findex.semantic.modes import Mode, Semantic, find
from findex.snippets import highlight, read_document, snippet_parts

Parts = list[tuple[str, bool]]  # (piece of text, is it a match?)


class BadQuery(ValueError):
    """The query is a fine string, but not a fine query. The message says why."""


@dataclass(frozen=True, slots=True)
class Hit:
    doc_id: int
    title: str
    score: float
    group: str
    snippet: Parts
    keyword_rank: int | None = None  # places in the two rankings of lab 08
    semantic_rank: int | None = None
    passage: tuple[int, int] | None = None  # the closest one, in characters


@dataclass(frozen=True, slots=True)
class SearchPage:
    query: str
    mode: Mode
    scorer: ScorerName
    k: int
    page: int
    total: int
    took_ms: float
    hits: list[Hit]

    @property
    def pages(self) -> int:
        return math.ceil(self.total / self.k)

    @property
    def first_rank(self) -> int:
        return (self.page - 1) * self.k + 1


@dataclass(frozen=True, slots=True)
class DocumentView:
    doc_id: int
    title: str
    source: str
    group: str
    tokens: int
    text: str


def query_terms(query: str) -> list[str]:
    """Words of a query that should be highlighted; raises BadQuery."""
    try:
        return parse(query).positive_terms()
    except QuerySyntaxError as exc:
        raise BadQuery(str(exc)) from exc


def run_search(
    index: Index,
    query: str,
    scorer: ScorerName = "bm25",
    k: int = 10,
    page: int = 1,
    mode: Mode = "keyword",
    semantic: Semantic | None = None,
) -> SearchPage:
    """One page of ranked results: documents (page-1)*k ... page*k of the ranking."""
    started = time.perf_counter()
    # a question for search by meaning does not have to be a valid query
    terms = [] if mode == "semantic" else query_terms(query)
    skip = (page - 1) * k
    try:
        total, found = find(index, query, mode, get_scorer(scorer), k, semantic, skip)
    except ValueError as exc:  # for example a phrase, but no positions in the index
        raise BadQuery(str(exc)) from exc
    hits = [show(index, hit, terms) for hit in found]
    took_ms = (time.perf_counter() - started) * 1000
    return SearchPage(query, mode, scorer, k, page, total, took_ms, hits)


def show(index: Index, hit: Found, terms: list[str]) -> Hit:
    """A result with everything a page needs to print it."""
    meta = index.doc_meta[hit.doc_id]
    text = read_document(meta.path)
    if hit.keyword_rank is None and hit.passage is not None:
        snippet = passage_snippet(text, hit.passage)
    else:
        snippet = best_snippet(text, terms)
    return Hit(
        doc_id=hit.doc_id,
        title=meta.title,
        score=hit.score,
        group=group_of(meta.path),
        snippet=snippet,
        keyword_rank=hit.keyword_rank,
        semantic_rank=hit.semantic_rank,
        passage=hit.passage,
    )


def passage_snippet(text: str, passage: tuple[int, int]) -> Parts:
    """The first words of the closest passage. Nothing is marked: it was found by
    its meaning. Quoted lines, "X writes:" and the signature are skipped if
    anything else is left."""
    start, end = passage
    lines = [ln for ln in text[start:end].split("\n") if ln.strip()]
    letter = itertools.takewhile(lambda ln: ln.strip() != "--", lines)
    own = [ln for ln in letter if not _QUOTE.match(ln) and not _WRITES.search(ln)]
    words = " ".join(" ".join(own or lines).split())
    if start > body_start(text):  # it begins in the middle of a sentence
        first_stop = _SENTENCE_END.search(words, 0, PASSAGE_WIDTH // 2)
        words = words[first_stop.end() :] if first_stop is not None else words
    return [(textwrap.shorten(words, PASSAGE_WIDTH, placeholder=" ..."), False)]


def best_snippet(text: str, terms: list[str]) -> Parts:
    """A snippet from the body of a post. Its header lines are used only when
    the words appear nowhere else: the title already shows the subject."""
    _, body = split_post(text)
    parts = snippet_parts(body, terms)
    if any(hit for _, hit in parts):
        return parts
    return snippet_parts(text, terms)


def get_document(index: Index, doc_id: int) -> DocumentView | None:
    """The whole document, or None if there is no such id."""
    meta = index.doc_meta.get(doc_id)
    if meta is None:
        return None
    return DocumentView(
        doc_id=doc_id,
        title=meta.title,
        source=meta.path.replace("\\", "/"),
        group=group_of(meta.path),
        tokens=index.doc_length(doc_id),
        text=read_document(meta.path),
    )


def group_of(path: str) -> str:
    """'data/20news/train/sci.space/60804.txt' -> 'sci.space', else ''."""
    parent = PurePosixPath(path.replace("\\", "/")).parent.name
    return parent if "." in parent else ""


# ---------------- a post, prepared for reading ----------------

PASSAGE_WIDTH = 240
_QUOTE = re.compile(r"\s{0,2}(?:[A-Za-z]{0,3}[>|]|: )")
_WRITES = re.compile(r"^In article\b|(?:writes|wrote|says|said)\s*:\s*$")
_SENTENCE_END = re.compile(r"[.!?]\s+(?=\S)")


@dataclass(frozen=True, slots=True)
class Line:
    parts: Parts
    quoted: bool  # starts with ">" or similar: words of an earlier post
    near: bool = False  # part of the passage that search by meaning found


def body_lines(
    body: str, terms: list[str], passage: tuple[int, int] = (0, 0)
) -> list[Line]:
    """The body line by line, with the matches marked, or the closest passage
    (its first and last character in `body`)."""
    lines: list[Line] = []
    current: Parts = []
    at = 0  # where the current line starts

    def close() -> None:
        nonlocal at
        text = "".join(piece for piece, _ in current)
        near = at < passage[1] and at + len(text) > passage[0]
        lines.append(Line(list(current), _QUOTE.match(text) is not None, near))
        current.clear()
        at += len(text) + 1

    for piece, hit in highlight(body, terms):
        first, *rest = piece.split("\n")
        if first:
            current.append((first, hit))
        for part in rest:
            close()
            if part:
                current.append((part, hit))
    close()
    return lines
