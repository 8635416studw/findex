"""Lab 02, M1: build an inverted index in ONE streaming pass.

    term -> postings sorted by doc_id, each posting = (doc_id, tf)

Three ways to store the postings (used for the memory study, M4):

  * "plain": list[PlainPosting]  (a normal frozen dataclass, has __dict__)
  * "slots": list[Posting]       (frozen dataclass with slots=True)  <- default
  * "array": (array('I') doc_ids, array('I') tfs)  (no Python objects at all)

Usage:
    uv run python -m findex.index data/ --out index.bin
    uv run python -m findex.index data/ --out index.pkl --format pickle
    uv run python -m findex.index data/ --out index.pkl --positions
"""

from __future__ import annotations

import argparse
import logging
import time
import tracemalloc
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from findex.corpus import Document, iter_documents
from findex.tokenize import tokenize

REPRESENTATIONS = ("plain", "slots", "array")
_EMPTY: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class Posting:
    """One document in a term's postings list. Frozen + slots -> hashable, small."""

    doc_id: int
    tf: int
    positions: tuple[int, ...] = ()  # filled only with --positions


@dataclass(frozen=True)
class PlainPosting:
    """Same fields WITHOUT slots: every instance carries a __dict__ (for M4 only)."""

    doc_id: int
    tf: int
    positions: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class DocMeta:
    """What we show in search results."""

    path: str
    title: str


@dataclass
class Index:
    # term -> list[Posting] / list[PlainPosting] / (array doc_ids, array tfs)
    postings: dict[str, object]
    doc_lengths: dict[int, int]  # doc_id -> number of tokens
    doc_meta: dict[int, DocMeta]  # doc_id -> path + title
    representation: str = "slots"
    has_positions: bool = False
    # doc_ids are 0..n_docs-1 because we number documents as we stream them

    @property
    def n_docs(self) -> int:
        return len(self.doc_lengths)

    def all_doc_ids(self) -> range:
        return range(self.n_docs)

    def doc_ids(self, term: str) -> Sequence[int]:
        """Sorted doc_ids that contain `term` (empty if unknown)."""
        plist = self.postings.get(term)
        if plist is None:
            return _EMPTY
        if self.representation == "array":
            return plist[0]  # type: ignore[index]
        return [p.doc_id for p in plist]  # type: ignore[union-attr]

    def tfs(self, term: str) -> Sequence[int]:
        plist = self.postings.get(term)
        if plist is None:
            return _EMPTY
        if self.representation == "array":
            return plist[1]  # type: ignore[index]
        return [p.tf for p in plist]  # type: ignore[union-attr]

    def df(self, term: str) -> int:
        """Document frequency: in how many documents the term appears."""
        return len(self.doc_ids(term))

    def n_postings(self) -> int:
        return sum(self.df(t) for t in self.postings)


def make_title(text: str, path: Path) -> str:
    """'Subject:' line for newsgroup posts, else the first non-empty line."""
    first = ""
    for line in text.split("\n", 60)[:60]:
        line = line.strip()
        if line.lower().startswith("subject:"):
            return line[len("subject:") :].strip()[:100] or path.name
        if not first and line:
            first = line
    return (first or path.name)[:100]


def build_index(
    docs: Iterable[Document],
    representation: str = "slots",
    positions: bool = False,
) -> Index:
    """One pass over the lazy document stream from lab 01.

    For each document: count its tokens in a small Counter, then "flush" that
    Counter into the postings and throw it away. Documents are numbered in the
    order they arrive, so appending keeps every postings list sorted by doc_id
    without any sorting step.
    """
    if representation not in REPRESENTATIONS:
        raise ValueError(f"unknown representation {representation!r}")
    if positions and representation == "array":
        raise ValueError("positions are only supported for plain/slots postings")

    posting_cls = PlainPosting if representation == "plain" else Posting
    if representation == "array":
        postings: defaultdict = defaultdict(lambda: (array("I"), array("I")))
    else:
        postings = defaultdict(list)  # __missing__ creates [] on first use
    doc_lengths: dict[int, int] = {}
    doc_meta: dict[int, DocMeta] = {}

    for doc_id, doc in enumerate(docs):
        counts: Counter[str] = Counter()
        where: defaultdict[str, list[int]] | None = (
            defaultdict(list) if positions else None
        )
        length = 0
        for pos, token in enumerate(tokenize(doc.text)):
            counts[token] += 1
            if where is not None:
                where[token].append(pos)
            length = pos + 1

        # flush this document's counter into the index
        for term, tf in counts.items():
            if representation == "array":
                ids, tfs = postings[term]
                ids.append(doc_id)
                tfs.append(tf)
            elif where is not None:
                postings[term].append(posting_cls(doc_id, tf, tuple(where[term])))
            else:
                postings[term].append(posting_cls(doc_id, tf))

        doc_lengths[doc_id] = length
        doc_meta[doc_id] = DocMeta(str(doc.path), make_title(doc.text, doc.path))

    return Index(
        postings=dict(postings),  # plain dict: no surprise inserts later
        doc_lengths=doc_lengths,
        doc_meta=doc_meta,
        representation=representation,
        has_positions=positions,
    )


def convert(index: Index, representation: str) -> Index:
    """Rebuild the same postings in another representation (no positions)."""
    if representation == index.representation:
        return index
    new: dict[str, object] = {}
    for term in index.postings:
        ids, tfs = index.doc_ids(term), index.tfs(term)
        if representation == "array":
            new[term] = (array("I", ids), array("I", tfs))
        else:
            cls = PlainPosting if representation == "plain" else Posting
            new[term] = [cls(d, t) for d, t in zip(ids, tfs, strict=True)]
    return Index(new, index.doc_lengths, index.doc_meta, representation, False)


def _format_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.0f} B" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def main(argv: list[str] | None = None) -> None:
    from findex.store import FORMATS, save  # local import: store imports index

    parser = argparse.ArgumentParser(description="Build and save the index.")
    parser.add_argument("root", type=Path, help="corpus directory or file")
    parser.add_argument("--out", type=Path, required=True, help="output file")
    parser.add_argument(
        "--format",
        choices=FORMATS,
        default="auto",
        help="auto: .pkl -> pickle, anything else -> binary",
    )
    parser.add_argument("--repr", choices=REPRESENTATIONS, default="slots")
    parser.add_argument("--positions", action="store_true", help="store positions")
    parser.add_argument("--limit", type=int, default=None, help="first N documents")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.ERROR, format="%(levelname)s: %(message)s")

    docs: Iterable[Document] = iter_documents(args.root)
    if args.limit is not None:
        docs = islice(docs, args.limit)

    tracemalloc.start()
    t0 = time.perf_counter()
    index = build_index(docs, args.repr, args.positions)
    t1 = time.perf_counter()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    t2 = time.perf_counter()
    fmt = save(index, args.out, args.format)
    t3 = time.perf_counter()

    print(f"documents:   {index.n_docs:,}")
    print(f"terms:       {len(index.postings):,}")
    print(f"postings:    {index.n_postings():,}")
    print(f"build time:  {t1 - t0:.2f} s")
    print(f"peak memory: {_format_bytes(peak)} (during build)")
    print(f"saved:       {args.out} ({fmt}, {_format_bytes(args.out.stat().st_size)})")
    print(f"save time:   {t3 - t2:.2f} s")


if __name__ == "__main__":
    main()
