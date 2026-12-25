"""M3 + M4: corpus statistics in a single lazy pass, plus an eager version.

Usage:
    uv run python -m findex.stats data/
    uv run python -m findex.stats data/ --limit 1000
    uv run python -m findex.stats data/ --limit 1000 --eager
"""

from __future__ import annotations

import argparse
import logging
import time
import tracemalloc
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from findex.corpus import Document, iter_documents
from findex.tokenize import tokenize

TOP_N = 50


@dataclass
class Stats:
    documents: int
    tokens: int
    counts: Counter[str]

    @property
    def vocabulary(self) -> int:
        return len(self.counts)


def compute_stats(docs: Iterable[Document]) -> Stats:
    """LAZY: one document and the Counter are the only things in memory."""
    counts: Counter[str] = Counter()
    n_docs = 0
    n_tokens = 0
    for doc in docs:
        n_docs += 1
        for token in tokenize(doc.text):
            counts[token] += 1
            n_tokens += 1
    return Stats(n_docs, n_tokens, counts)


def compute_stats_eager(docs: Iterable[Document]) -> Stats:
    """EAGER (on purpose, for comparison): build full lists at every stage."""
    all_docs = list(docs)  # every document text in memory at once
    all_tokens = [t for d in all_docs for t in list(tokenize(d.text))]  # every token
    counts = Counter(all_tokens)
    return Stats(len(all_docs), len(all_tokens), counts)


def _format_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024
    return f"{n} B"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Corpus statistics (lab 01).")
    parser.add_argument("root", type=Path, help="corpus directory or file")
    parser.add_argument("--limit", type=int, default=None, help="first N documents")
    parser.add_argument("--eager", action="store_true", help="use the list version")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    docs = iter_documents(args.root)
    if args.limit is not None:
        docs = islice(docs, args.limit)  # still lazy: stops after N documents

    tracemalloc.start()
    start = time.perf_counter()
    stats = (compute_stats_eager if args.eager else compute_stats)(docs)
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"version:     {'eager' if args.eager else 'lazy'}")
    print(f"documents:   {stats.documents:,}")
    print(f"tokens:      {stats.tokens:,}")
    print(f"vocabulary:  {stats.vocabulary:,}")
    print(f"elapsed:     {elapsed:.2f} s")
    print(f"peak memory: {_format_bytes(peak)}")
    print(f"\nTop {TOP_N} terms:")
    for rank, (term, count) in enumerate(stats.counts.most_common(TOP_N), start=1):
        print(f"{rank:>3}. {term:<20} {count:,}")


if __name__ == "__main__":
    main()
