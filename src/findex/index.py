"""Lab 02 + 03: the inverted index.

Lab 02, M1: build it in ONE streaming pass.
    term -> postings sorted by doc_id, each posting = (doc_id, tf[, positions])

Three ways to store the postings (used for the memory study):
  * "plain": list[PlainPosting]  (a normal frozen dataclass, has __dict__)
  * "slots": list[Posting]       (frozen dataclass with slots=True)
  * "array": (array('I') doc_ids, array('I') tfs[, array('I') positions])

Lab 03, M1: `Index` behaves like a built-in read-only mapping term -> postings:
    len(index)          number of distinct terms
    "nasa" in index     is the term in the vocabulary? (dict lookup, no copying)
    index["nasa"]       list[Posting] for that term (KeyError if unknown)
    for term in index   iterate over the vocabulary
    bool(index)         True if it has at least one document
    index("query")      ranked search, same as findex.rank.search(index, ...)
    with open_index(path) as index: ...   loads, then always cleans up

Usage:
    uv run python -m findex.index data/ --out index.bin --positions
"""

from __future__ import annotations

import argparse
import functools
import logging
import time
import tracemalloc
from array import array
from collections import Counter, defaultdict
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Literal

from findex.corpus import Document, iter_documents
from findex.timing import timed
from findex.tokenize import tokenize

log = logging.getLogger("findex.index")

Representation = Literal["plain", "slots", "array"]
REPRESENTATIONS: tuple[Representation, ...] = ("plain", "slots", "array")
_EMPTY: tuple[int, ...] = ()
CACHE_SIZE = 256


@dataclass(frozen=True, slots=True)
class Posting:
    """One document in a term's postings list. Frozen + slots -> hashable, small."""

    doc_id: int
    tf: int
    positions: tuple[int, ...] = ()  # filled only with --positions


@dataclass(frozen=True)
class PlainPosting:
    """Same fields WITHOUT slots: every instance carries a __dict__ (lab 02 M4)."""

    doc_id: int
    tf: int
    positions: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class DocMeta:
    """What we show in search results."""

    path: str
    title: str


class Index(Mapping[str, list[Posting]]):
    """Read-only mapping: term -> list[Posting], plus document statistics.

    Inheriting collections.abc.Mapping gives get(), keys(), items(), values()
    for free once __getitem__, __iter__ and __len__ exist.
    """

    def __init__(
        self,
        postings: dict[str, Any],
        doc_lengths: dict[int, int],
        doc_meta: dict[int, DocMeta],
        representation: Representation = "slots",
        has_positions: bool = False,
    ) -> None:
        # raw storage; the shape depends on `representation` (see module doc)
        self.postings = postings
        self.doc_lengths = doc_lengths  # doc_id -> number of tokens
        self.doc_meta = doc_meta  # doc_id -> path + title
        self.representation = representation
        self.has_positions = has_positions
        self._closed = False
        self._init_cache()

    # ----- cache for query -> matching doc_ids (lab 03 M4) -----

    def _init_cache(self) -> None:
        # lru_cache needs hashable arguments. Decorating the method directly
        # would make `self` part of every key (Index is unhashable: it defines
        # __eq__) and the cache would keep every index alive forever. So each
        # index wraps its own bound method in its own lru_cache instead.
        self.matching_ids = functools.lru_cache(maxsize=CACHE_SIZE)(self._matching_ids)

    def _matching_ids(self, query: str) -> tuple[int, ...]:
        """Boolean part of a query: sorted doc_ids that match it."""
        from findex.query import parse  # query.py imports nothing from here

        self._check_open()
        return tuple(parse(query).evaluate(self))

    # ----- Mapping protocol -----

    def __getitem__(self, term: str) -> list[Posting]:
        self._check_open()
        plist = self.postings[term]  # KeyError for unknown terms, like a dict
        if self.representation != "array":
            return plist
        ids, tfs = plist[0], plist[1]
        if not self.has_positions:
            return [Posting(d, t) for d, t in zip(ids, tfs, strict=True)]
        pos = plist[2]
        out: list[Posting] = []
        offset = 0
        for d, t in zip(ids, tfs, strict=True):
            out.append(Posting(d, t, tuple(pos[offset : offset + t])))
            offset += t
        return out

    def __iter__(self) -> Iterator[str]:
        return iter(self.postings)

    def __len__(self) -> int:
        """Number of distinct terms (the size of the mapping)."""
        return len(self.postings)

    def __contains__(self, term: object) -> bool:
        # Mapping's default would call __getitem__ and build the whole list
        return term in self.postings

    # ----- other dunders -----

    def __bool__(self) -> bool:
        """An index is "truthy" when it has documents (not terms)."""
        return self.num_docs > 0

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(num_docs={self.num_docs}, "
            f"num_terms={len(self)}, representation={self.representation!r}, "
            f"positions={self.has_positions})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Index):
            return NotImplemented  # let Python try the other side / fall back
        if (self.doc_lengths, self.doc_meta) != (other.doc_lengths, other.doc_meta):
            return False
        if self.postings.keys() != other.postings.keys():
            return False
        return all(
            list(self.doc_ids(t)) == list(other.doc_ids(t))
            and list(self.tfs(t)) == list(other.tfs(t))
            for t in self.postings
        )

    # defining __eq__ removes the inherited __hash__; an index is a mutable
    # container, so it must stay unhashable (like dict and list)
    # type: ignore reason: typeshed declares __hash__ as a method, but setting
    # it to None is the documented way to mark a class unhashable
    __hash__ = None  # type: ignore[assignment]

    def __call__(self, query: str, scorer: Any = None, k: int = 10) -> list[Any]:
        """index("space shuttle") -> ranked results."""
        from findex.rank import search

        return search(self, query, scorer, k)

    def __enter__(self) -> Index:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Release memory and the cache. Using the index afterwards is an error."""
        if self._closed:
            return
        self.matching_ids.cache_clear()
        self.postings = {}
        self._closed = True
        log.debug("index closed")

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("index is closed")

    # ----- pickle: the lru_cache wrapper cannot be pickled -----

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("matching_ids", None)
        state.pop("avg_doc_length", None)  # cached_property value
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._init_cache()

    # ----- statistics -----

    @property
    def num_docs(self) -> int:
        return len(self.doc_lengths)

    n_docs = num_docs  # lab 02 name

    @functools.cached_property
    def avg_doc_length(self) -> float:
        """Computed once on first use, then stored on the instance."""
        return sum(self.doc_lengths.values()) / self.num_docs if self.num_docs else 0.0

    def doc_length(self, doc_id: int) -> int:
        return self.doc_lengths[doc_id]

    def all_doc_ids(self) -> range:
        # doc_ids are 0..num_docs-1 because documents are numbered as streamed
        return range(self.num_docs)

    def df(self, term: str) -> int:
        """Document frequency: in how many documents the term appears."""
        plist = self.postings.get(term)
        if plist is None:
            return 0
        return len(plist[0]) if self.representation == "array" else len(plist)

    def doc_ids(self, term: str) -> Sequence[int]:
        """Sorted doc_ids that contain `term` (empty if unknown)."""
        plist = self.postings.get(term)
        if plist is None:
            return _EMPTY
        if self.representation == "array":
            return plist[0]
        return [p.doc_id for p in plist]

    def tfs(self, term: str) -> Sequence[int]:
        plist = self.postings.get(term)
        if plist is None:
            return _EMPTY
        if self.representation == "array":
            return plist[1]
        return [p.tf for p in plist]

    def positions_flat(self, term: str) -> Sequence[int]:
        """All positions of `term`, posting after posting (for saving)."""
        plist = self.postings.get(term)
        if plist is None or not self.has_positions:
            return _EMPTY
        if self.representation == "array":
            return plist[2]
        return [pos for p in plist for pos in p.positions]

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


def count_tokens(
    text: str, positions: bool = False
) -> tuple[Counter[str], dict[str, list[int]] | None, int]:
    """One document -> (term counts, term positions or None, number of tokens).

    Shared by build_index (lab 02) and build_partial (lab 05), so both build
    exactly the same postings.
    """
    counts: Counter[str] = Counter()
    where: defaultdict[str, list[int]] | None = defaultdict(list) if positions else None
    length = 0
    for pos, token in enumerate(tokenize(text)):
        counts[token] += 1
        if where is not None:
            where[token].append(pos)
        length = pos + 1
    return counts, where, length


@timed
def build_index(
    docs: Iterable[Document],
    representation: Representation = "slots",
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

    posting_cls = PlainPosting if representation == "plain" else Posting
    postings: defaultdict[str, Any]
    if representation == "array" and positions:
        postings = defaultdict(lambda: (array("I"), array("I"), array("I")))
    elif representation == "array":
        postings = defaultdict(lambda: (array("I"), array("I")))
    else:
        postings = defaultdict(list)  # __missing__ creates [] on first use
    doc_lengths: dict[int, int] = {}
    doc_meta: dict[int, DocMeta] = {}

    for doc_id, doc in enumerate(docs):
        counts, where, length = count_tokens(doc.text, positions)

        # flush this document's counter into the index
        for term, tf in counts.items():
            if representation == "array":
                arrays = postings[term]
                arrays[0].append(doc_id)
                arrays[1].append(tf)
                if where is not None:
                    arrays[2].extend(where[term])
            elif where is not None:
                postings[term].append(posting_cls(doc_id, tf, tuple(where[term])))
            else:
                postings[term].append(posting_cls(doc_id, tf))

        doc_lengths[doc_id] = length
        doc_meta[doc_id] = DocMeta(
            doc.location, doc.title or make_title(doc.text, doc.path)
        )

    return Index(
        postings=dict(postings),  # plain dict: no surprise inserts later
        doc_lengths=doc_lengths,
        doc_meta=doc_meta,
        representation=representation,
        has_positions=positions,
    )


def convert(index: Index, representation: Representation) -> Index:
    """Rebuild the same postings in another representation (no positions)."""
    if representation == index.representation:
        return index
    new: dict[str, Any] = {}
    for term in index.postings:
        ids, tfs = index.doc_ids(term), index.tfs(term)
        if representation == "array":
            new[term] = (array("I", ids), array("I", tfs))
        else:
            cls = PlainPosting if representation == "plain" else Posting
            new[term] = [cls(d, t) for d, t in zip(ids, tfs, strict=True)]
    return Index(new, index.doc_lengths, index.doc_meta, representation, False)


@contextmanager
def open_index(path: Path | str) -> Generator[Index, None, None]:
    """with open_index("index.bin") as index: ...

    Code before `yield` runs on entering the with-block, code in `finally`
    runs on leaving it, also when the block raised an exception.
    """
    from findex.store import load

    index = load(path)
    log.info("opened %s: %r", path, index)
    try:
        yield index
    finally:
        index.close()
        log.info("closed %s", path)


def _format_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.0f} B" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def main(argv: list[str] | None = None) -> None:
    from findex.store import FORMATS, save

    parser = argparse.ArgumentParser(description="Build and save the index.")
    parser.add_argument("root", type=Path, help="corpus directory or file")
    parser.add_argument("--out", type=Path, required=True, help="output file")
    parser.add_argument(
        "--format",
        choices=FORMATS,
        default="auto",
        help="auto: .pkl -> pickle, anything else -> binary",
    )
    parser.add_argument("--repr", choices=REPRESENTATIONS, default="array")
    parser.add_argument(
        "--positions", action="store_true", help="store positions (needed for phrases)"
    )
    parser.add_argument("--limit", type=int, default=None, help="first N documents")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.ERROR, format="%(message)s")
    logging.getLogger("findex.timed").setLevel(logging.INFO)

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

    print(repr(index))
    print(f"documents:   {index.num_docs:,}")
    print(f"terms:       {len(index):,}")
    print(f"postings:    {index.n_postings():,}")
    print(f"build time:  {t1 - t0:.2f} s")
    print(f"peak memory: {_format_bytes(peak)} (during build)")
    print(f"saved:       {args.out} ({fmt}, {_format_bytes(args.out.stat().st_size)})")
    print(f"save time:   {t3 - t2:.2f} s")


if __name__ == "__main__":
    main()
