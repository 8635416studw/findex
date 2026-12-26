"""What the routes do, without any web framework.

Plain functions over the Index of labs 02 and 03, returning plain dataclasses,
so the JSON routes and the HTML pages share one implementation and it can be
tested without HTTP.
"""

import math
import re
import time
from dataclasses import dataclass
from pathlib import PurePosixPath

from findex.index import Index
from findex.query import QuerySyntaxError, parse
from findex.rank import ScorerName, get_scorer, search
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


@dataclass(frozen=True, slots=True)
class SearchPage:
    query: str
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
    index: Index, query: str, scorer: ScorerName = "bm25", k: int = 10, page: int = 1
) -> SearchPage:
    """One page of ranked results: documents (page-1)*k ... page*k of the ranking."""
    started = time.perf_counter()
    terms = query_terms(query)
    try:
        total = len(index.matching_ids(query))
    except ValueError as exc:  # a phrase, but the index has no positions
        raise BadQuery(str(exc)) from exc

    first = (page - 1) * k
    hits: list[Hit] = []
    if first < total:
        # the heap keeps the best page*k documents; only the last k are shown
        for r in search(index, query, get_scorer(scorer), first + k)[first:]:
            path = index.doc_meta[r.doc_id].path
            hits.append(
                Hit(
                    doc_id=r.doc_id,
                    title=r.title,
                    score=r.score,
                    group=group_of(path),
                    snippet=best_snippet(read_document(path), terms),
                )
            )
    took_ms = (time.perf_counter() - started) * 1000
    return SearchPage(query, scorer, k, page, total, took_ms, hits)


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

_HEADER = re.compile(r"([A-Z][A-Za-z-]*):\s+(\S.*)")
SHOWN_HEADERS = ("From", "Date", "Organization", "Summary", "Keywords")
_QUOTE = re.compile(r"\s{0,2}(?:[A-Za-z]{0,3}[>|]|: )")


@dataclass(frozen=True, slots=True)
class Line:
    parts: Parts
    quoted: bool  # starts with ">" or similar: words of an earlier post


def split_post(text: str) -> tuple[list[tuple[str, str]], str]:
    """Usenet header lines worth showing, and the body.

    A text that does not start with "Name: value" lines is all body.
    """
    lines = text.split("\n")
    end = next((i for i, line in enumerate(lines) if not line.strip()), len(lines))
    headers: list[tuple[str, str]] = []
    for line in lines[:end]:
        match = _HEADER.fullmatch(line.strip())
        if match is not None:
            headers.append((match.group(1), match.group(2)))
        elif not line[0].isspace():  # a continuation line starts with a space
            return [], text.strip("\n")
    if not headers:
        return [], text.strip("\n")
    shown = [(name, value) for name, value in headers if name in SHOWN_HEADERS]
    return shown, "\n".join(lines[end:]).strip("\n")


def body_lines(body: str, terms: list[str]) -> list[Line]:
    """The body line by line, with the matches marked."""
    lines: list[Line] = []
    current: Parts = []

    def close() -> None:
        text = "".join(piece for piece, _ in current)
        lines.append(Line(list(current), _QUOTE.match(text) is not None))
        current.clear()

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
