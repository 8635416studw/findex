"""Lab 08: load an index once and search it many times, like the web service.

    python scripts/searches_lab08.py data/lab08/index.bin --repeat 25

It uses only what both the lab 07 and the lab 08 code have, so the benchmark and
the profilers run it with either of them (they set PYTHONPATH). The cache for the
boolean part of a query is emptied before every search: a repeated query would
otherwise measure the cache.

Prints one JSON object: the load time and the times of every query, in ms.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from findex.rank import search
from findex.store import load

QUERIES = {
    "common term": "the",
    "half of the posts": "article",
    "rare term": "leniency",
    "3 terms, all of them": "space shuttle launch",
    "3 common terms, any": "the OR of OR and",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("--repeat", type=int, default=25)
    parser.add_argument("--mmap", action="store_true", help="lab 08 only")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)

    started = time.perf_counter()
    index = load(args.index, mmap=True) if args.mmap else load(args.index)
    report: dict[str, object] = {"load_ms": (time.perf_counter() - started) * 1000}
    # lab 08 caches arrays in `matching`, lab 07 tuples in `matching_ids`
    cached = getattr(index, "matching", index.matching_ids)

    queries: dict[str, object] = {}
    for name, query in QUERIES.items():
        search(index, query)  # warm up: imports, compiled expressions
        times: list[float] = []
        for _ in range(args.repeat):
            cached.cache_clear()
            started = time.perf_counter()
            search(index, query)
            times.append((time.perf_counter() - started) * 1000)
        queries[name] = {"query": query, "matches": len(cached(query)), "ms": times}
    report["queries"] = queries
    print(json.dumps(report))


if __name__ == "__main__":
    main()
