"""Lab 02: all measurements for the report in one command.

    uv run python -m findex.bench data/ --write-readme

It measures, on the same corpus:
  1. memory study (M4): plain dataclass / slots dataclass / array('I') pairs,
     plus the cost of the optional positions;
  2. save/load (M3): pickle vs our binary format;
  3. search (M2): merge vs set on the two most common and two rarest terms.

With --write-readme the tables replace the block between
<!-- BENCH:START --> and <!-- BENCH:END --> in docs/lab-reports.md.
"""

from __future__ import annotations

import argparse
import gc
import logging
import platform
import sys
import tempfile
import time
import timeit
import tracemalloc
from collections.abc import Callable
from itertools import islice
from pathlib import Path

from findex.corpus import iter_documents
from findex.index import Index, Representation, build_index
from findex.search import Engine, evaluate
from findex.store import load, save

START, END = "<!-- BENCH:START -->", "<!-- BENCH:END -->"


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.0f} B" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def timed[T](fn: Callable[[], T]) -> tuple[T, float]:
    """Run fn() once; return its result and the seconds it took."""
    t0 = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - t0


def measured_build(
    root: Path,
    limit: int | None,
    representation: Representation,
    positions: bool = False,
) -> tuple[Index, int, float]:
    """Build under tracemalloc; return (index, peak bytes, seconds)."""
    gc.collect()
    docs = iter_documents(root)
    if limit is not None:
        docs = islice(docs, limit)
    tracemalloc.start()
    index, seconds = timed(lambda: build_index(docs, representation, positions))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return index, peak, seconds


def best_load_time(path: Path) -> float:
    """Best of 3 loads (just one if a load takes more than a second)."""
    best = float("inf")
    for _ in range(3):
        gc.collect()
        _, seconds = timed(lambda: load(path))
        best = min(best, seconds)
        if seconds > 1:
            break
    return best


def memory_study(root: Path, limit: int | None, tmp: Path) -> list[str]:
    rows: list[str] = []
    labels = {
        "plain": "`list[PlainPosting]`, plain `@dataclass`",
        "slots": "`list[Posting]`, `slots=True`",
        "array": "`array('I')` pairs (doc_ids, tfs), no objects",
    }
    n_postings = 0
    for rep in ("plain", "slots", "array"):
        print(f"  building ({rep}) ...", flush=True)
        index, peak, seconds = measured_build(root, limit, rep)
        n_postings = index.n_postings()
        path = tmp / f"{rep}.pkl"
        save(index, path, "pickle")
        size = path.stat().st_size
        del index
        load_s = best_load_time(path)
        rows.append(
            f"| {labels[rep]} | {fmt_bytes(peak)} | {peak / n_postings:.0f} B "
            f"| {fmt_bytes(size)} | {load_s:.2f} s | {seconds:.1f} s |"
        )

    print("  building (slots + positions) ...", flush=True)
    index, peak, seconds = measured_build(root, limit, "slots", positions=True)
    path = tmp / "positions.pkl"
    save(index, path, "pickle")
    size = path.stat().st_size
    del index
    load_s = best_load_time(path)
    rows.append(
        f"| `list[Posting]`, `slots=True` **+ positions** | {fmt_bytes(peak)} "
        f"| {peak / n_postings:.0f} B | {fmt_bytes(size)} | {load_s:.2f} s "
        f"| {seconds:.1f} s |"
    )
    return [
        f"Postings in the index: **{n_postings:,}**. "
        "File size and load time are for pickle (the binary format stores the "
        "same numbers for every row, so it would hide the difference).",
        "",
        "| Representation | Peak build memory | Peak memory per posting "
        "| Index file size (pickle) | Load time | Build time |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
    ]


def store_save(index: Index, tmp: Path) -> dict[str, float]:
    """Save the same index in both formats; return the save times."""
    save_times: dict[str, float] = {}
    for fmt in ("pickle", "binary"):
        gc.collect()
        _, save_times[fmt] = timed(lambda f=fmt: save(index, tmp / f"index.{f}", f))
    return save_times


def store_table(save_times: dict[str, float], tmp: Path) -> list[str]:
    rows: list[str] = []
    for fmt, save_s in save_times.items():
        path = tmp / f"index.{fmt}"
        load_s = best_load_time(path)
        rows.append(
            f"| {fmt} | {fmt_bytes(path.stat().st_size)} | {save_s:.2f} s "
            f"| {load_s:.2f} s |"
        )
    return [
        "Same index (`slots` representation) saved in both formats:",
        "",
        "| Format | File size | Save time | Load time |",
        "|---|---:|---:|---:|",
        *rows,
    ]


def pick_terms(index: Index) -> tuple[list[str], list[str]]:
    """Two most common terms and two rarest 'real' words (letters only, 4+)."""
    by_df = sorted(index.postings, key=lambda t: (-index.df(t), t))
    common = by_df[:2]
    words = [t for t in index.postings if t.isalpha() and len(t) >= 4]
    rare = sorted(words, key=lambda t: (index.df(t), t))[:2]
    return common, rare


def per_query_us(index: Index, query: str, engine: Engine) -> float:
    timer = timeit.Timer(lambda: evaluate(index, query, engine))
    number, _ = timer.autorange()
    best = min(timer.repeat(repeat=3, number=number))
    return best / number * 1e6


def search_study(index: Index) -> list[str]:
    (c1, c2), (r1, r2) = pick_terms(index)
    queries = [
        f"{c1} {c2}",
        f"{c1} OR {c2}",
        f"{c1} NOT {c2}",
        f"{r1} {r2}",
        f"{r1} OR {r2}",
        f"{c1} {r1}",
    ]
    rows: list[str] = []
    for q in queries:
        hits_m = evaluate(index, q, "merge")
        hits_s = evaluate(index, q, "set")
        assert hits_m == hits_s, f"engines disagree on {q!r}"
        m = per_query_us(index, q, "merge")
        s = per_query_us(index, q, "set")
        faster = "merge" if m < s else "set"
        rows.append(
            f"| `{q}` | {len(hits_m):,} | {m:,.1f} µs | {s:,.1f} µs | {faster} |"
        )
    return [
        f"Most common terms: `{c1}` (df {index.df(c1):,}), "
        f"`{c2}` (df {index.df(c2):,}). Rarest: `{r1}` (df {index.df(r1)}), "
        f"`{r2}` (df {index.df(r2)}). Index loaded from the binary file; both "
        "engines return identical results (checked).",
        "",
        "| Query | Matches | merge | set | Faster |",
        "|---|---:|---:|---:|---|",
        *rows,
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Lab 02 measurements.")
    parser.add_argument("root", type=Path, help="corpus directory")
    parser.add_argument("--limit", type=int, default=None, help="first N documents")
    parser.add_argument("--write-readme", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.ERROR)

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        print("1/3 memory study", flush=True)
        memory = memory_study(args.root, args.limit, tmp)

        print("2/3 save/load", flush=True)
        index, _, _ = measured_build(args.root, args.limit, "slots")
        n_docs = index.n_docs
        save_times = store_save(index, tmp)
        del index  # load with nothing else in memory, like a fresh search process
        store = store_table(save_times, tmp)
        binary_path = tmp / "index.binary"

        print("3/3 search benchmark", flush=True)
        search = search_study(load(binary_path))

    env = (
        f"Corpus: {n_docs:,} documents"
        f"{f' (--limit {args.limit})' if args.limit else ''}. "
        f"Python {platform.python_version()} on {platform.system()} "
        f"{platform.machine()}."
    )
    block = "\n".join(
        [
            START,
            env,
            "",
            "#### Memory study (M4)",
            "",
            *memory,
            "",
            "#### Save / load (M3)",
            "",
            *store,
            "",
            "#### Search: merge vs set (M2)",
            "",
            *search,
            END,
        ]
    )
    print()
    print(block)

    if args.write_readme:
        readme = Path("docs/lab-reports.md")
        text = readme.read_text(encoding="utf-8")
        if START not in text or END not in text:
            sys.exit("docs/lab-reports.md has no BENCH markers")
        before = text.split(START)[0]
        after = text.split(END, 1)[1]
        readme.write_text(before + block + after, encoding="utf-8")
        print("\ndocs/lab-reports.md updated.")


if __name__ == "__main__":
    main()
