"""Lab 02, M2: Boolean search over a saved index.

Query language (evaluated strictly left to right):
    space between words  -> AND       nasa orbit
    OR                   -> OR        nasa OR esa
    NOT                  -> AND NOT   space NOT shuttle
    a leading NOT means "all documents except ..."
Operators must be UPPERCASE; lowercase "or"/"not" are ordinary words.
Every word goes through the same tokenize() as the documents (NFC + casefold).

Two engines that must give identical results:
    merge: two-pointer walks over the sorted doc_id lists (O(n + m), no extra memory)
    set:   Python set operations, then sorted() for a stable output

Lab 03: the CLI now does RANKED search with the full query language from
query.py (parentheses, phrases, precedence) and prints snippets. The lab 02
left-to-right boolean mode is still there with --boolean.

Usage:
    uv run python -m findex.search index.bin '"space shuttle" (nasa OR esa)'
    uv run python -m findex.search index.bin "encryption NOT clipper" --scorer tfidf
    uv run python -m findex.search index.bin "space shuttle" --repeat 2   # cache hit
    uv run python -m findex.search index.bin "nasa OR esa" --boolean --engine set
"""

from __future__ import annotations

import argparse
import logging
import time
import tracemalloc
from bisect import bisect_left
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from findex.index import Index
from findex.tokenize import tokenize

OPERATORS = ("AND", "OR", "NOT")


# ---------- two-pointer merges over sorted lists ----------


SKEW = 16  # if one list is 16x shorter, binary-search instead of walking


def intersect(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """a AND b."""
    if len(a) > len(b):
        a, b = b, a
    if len(a) * SKEW < len(b):
        return _intersect_skewed(a, b)
    out: list[int] = []
    i = j = 0
    while i < len(a) and j < len(b):
        x, y = a[i], b[j]
        if x == y:
            out.append(x)
            i += 1
            j += 1
        elif x < y:
            i += 1
        else:
            j += 1
    return out


def _intersect_skewed(small: Sequence[int], big: Sequence[int]) -> list[int]:
    """Still a left-to-right walk, but jump through `big` with bisect.

    Cost O(len(small) * log(len(big))) instead of O(len(small) + len(big)):
    a rare term AND a common term no longer pays for the common one.
    """
    out: list[int] = []
    lo = 0
    for x in small:
        lo = bisect_left(big, x, lo)
        if lo == len(big):
            break
        if big[lo] == x:
            out.append(x)
            lo += 1
    return out


def union(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """a OR b."""
    out: list[int] = []
    i = j = 0
    while i < len(a) and j < len(b):
        x, y = a[i], b[j]
        if x == y:
            out.append(x)
            i += 1
            j += 1
        elif x < y:
            out.append(x)
            i += 1
        else:
            out.append(y)
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out


def difference(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """a AND NOT b."""
    out: list[int] = []
    i = j = 0
    while i < len(a):
        if j >= len(b) or a[i] < b[j]:
            out.append(a[i])
            i += 1
        elif a[i] == b[j]:
            i += 1
            j += 1
        else:
            j += 1
    return out


# ---------- the same three operations with sets ----------


def set_intersect(a: Sequence[int], b: Sequence[int]) -> list[int]:
    return sorted(set(a) & set(b))


def set_union(a: Sequence[int], b: Sequence[int]) -> list[int]:
    return sorted(set(a) | set(b))


def set_difference(a: Sequence[int], b: Sequence[int]) -> list[int]:
    return sorted(set(a) - set(b))


Op = Callable[[Sequence[int], Sequence[int]], list[int]]
Engine = Literal["merge", "set"]
Operator = Literal["AND", "OR", "NOT"]
ENGINES: dict[Engine, dict[Operator, Op]] = {
    "merge": {"AND": intersect, "OR": union, "NOT": difference},
    "set": {"AND": set_intersect, "OR": set_union, "NOT": set_difference},
}


# ---------- parsing and evaluation ----------


def parse(query: str) -> list[tuple[Operator, str]]:
    """'a b OR c NOT d' -> [('AND','a'), ('AND','b'), ('OR','c'), ('NOT','d')]."""
    items: list[tuple[Operator, str]] = []
    op: Operator = "AND"
    for word in query.split():
        if word == "AND" or word == "OR" or word == "NOT":
            op = word  # narrowed to Literal["AND", "OR", "NOT"]
            continue
        items.append((op, word))
        op = "AND"
    return items


def _operand(index: Index, word: str, engine: Engine) -> Sequence[int]:
    """doc_ids for one query word (a word like 'e-mail' stays one token)."""
    terms = list(tokenize(word))
    if not terms:
        return ()
    result: Sequence[int] = index.doc_ids(terms[0])
    for term in terms[1:]:
        result = ENGINES[engine]["AND"](result, index.doc_ids(term))
    return result


def evaluate(index: Index, query: str, engine: Engine = "merge") -> list[int]:
    """Return the sorted doc_ids that match `query`."""
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}")
    ops = ENGINES[engine]
    items = parse(query)
    if not items:
        return []
    first_op, first_word = items[0]
    first = _operand(index, first_word, engine)
    if first_op == "NOT":
        result: Sequence[int] = ops["NOT"](index.all_doc_ids(), first)
    else:
        result = first
    for op, word in items[1:]:
        result = ops[op](result, _operand(index, word, engine))
    return list(result)


def _format_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.0f} B" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def main(argv: list[str] | None = None) -> None:
    from findex.index import open_index
    from findex.query import parse as parse_tree
    from findex.rank import SCORERS, SearchResult, search
    from findex.snippets import make_snippet, read_document

    parser = argparse.ArgumentParser(description="Search a saved index.")
    parser.add_argument("index", type=Path, help="file made by findex.index")
    parser.add_argument("query", help="e.g. '\"space shuttle\" (nasa OR esa)'")
    parser.add_argument("--scorer", choices=tuple(SCORERS), default="bm25")
    parser.add_argument("-k", "--top", type=int, default=10, help="how many to show")
    parser.add_argument(
        "--repeat", type=int, default=1, help="run the query N times (cache demo)"
    )
    parser.add_argument(
        "--boolean", action="store_true", help="lab 02 mode: unranked, left to right"
    )
    parser.add_argument("--engine", choices=tuple(ENGINES), default="merge")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="  [log] %(message)s")
    for name in ("findex.timed", "findex.cache", "findex.index"):
        logging.getLogger(name).setLevel(logging.INFO)

    tracemalloc.start()
    t0 = time.perf_counter()
    with open_index(args.index) as index:
        if args.boolean:  # lab 02 behaviour
            hits = evaluate(index, args.query, args.engine)
            print(f'query:       "{args.query}"  (boolean, engine: {args.engine})')
            print(f"matches:     {len(hits):,} of {index.num_docs:,} documents")
            for doc_id in hits[: args.top]:
                print(f"  [{doc_id:>6}] {index.doc_meta[doc_id].title}")
        else:
            scorer = SCORERS[args.scorer]
            terms = parse_tree(args.query).positive_terms()
            results: list[SearchResult] = []
            for _ in range(max(1, args.repeat)):
                results = search(index, args.query, scorer, args.top)
            print(f"query:   {args.query}")
            print(f"tree:    {parse_tree(args.query)!r}")
            print(f"scorer:  {scorer!r}")
            print(f"matches: {len(index.matching_ids(args.query)):,} documents\n")
            for rank, r in enumerate(results, start=1):
                print(f"{rank:>2}. {r.score:7.3f}  [{r.doc_id}] {r.title}")
                text = read_document(index.doc_meta[r.doc_id].path)
                print(f"    {make_snippet(text, terms)}\n")
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"total time:  {elapsed:.3f} s")
    print(f"peak memory: {_format_bytes(peak)}")


if __name__ == "__main__":
    main()
