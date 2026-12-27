"""Lab 03: everything the report needs, measured on YOUR index, in one command.

    uv run python -m findex.report index.bin --data data/ --write-readme

It writes, between <!-- LAB3:START --> and <!-- LAB3:END --> in docs/lab-reports.md:
  1. the three ranking sanity checks,
  2. the precision@5 table (TF-IDF vs BM25),
  3. a log trace showing @timed and an lru_cache hit,
  4. one ranked search with snippets (parentheses + a phrase).
"""

from __future__ import annotations

import argparse
import logging
import sys
from itertools import islice
from pathlib import Path

from findex.corpus import iter_documents
from findex.evaluation import load_qrels, table
from findex.index import Index, Posting, build_index, open_index
from findex.query import parse
from findex.rank import BM25, TfIdf, search
from findex.snippets import make_snippet, read_document

START, END = "<!-- LAB3:START -->", "<!-- LAB3:END -->"
DEMO_QUERY = '"space shuttle" (nasa OR launch) NOT russian'


def _words(index: Index) -> list[str]:
    return [t for t in index if t.isascii() and t.isalpha() and len(t) >= 4]


def pick_terms(index: Index) -> tuple[str, str]:
    """A common real word (in < half the docs) and a rare one (2-5 docs)."""
    words = _words(index) or list(index)
    half = index.num_docs / 2
    common = max((t for t in words if index.df(t) < half), key=index.df, default=None)
    common = common or max(words, key=index.df)
    rare_pool = sorted(t for t in words if 2 <= index.df(t) <= 5 and len(t) >= 6)
    if rare_pool:
        rare = rare_pool[len(rare_pool) // 2]
    else:  # tiny corpus: just take the rarest word
        rare = min(words, key=lambda t: (index.df(t), t))
    return common, rare


def typical_doc(index: Index) -> int:
    """The document whose length is closest to the average."""
    avg = index.avg_doc_length
    return min(index.doc_lengths, key=lambda d: abs(index.doc_lengths[d] - avg))


def sanity(index: Index) -> list[str]:
    bm25, tfidf = BM25(), TfIdf()
    common, rare = pick_terms(index)
    doc = typical_doc(index)
    dl = index.doc_length(doc)
    lines = [
        f"Corpus: N = {index.num_docs:,} documents, average length "
        f"{index.avg_doc_length:.0f} tokens. Common word `{common}` "
        f"(df {index.df(common):,}), rare word `{rare}` (df {index.df(rare)}).",
        "",
        "**1. A rare term outranks a common one.** One occurrence (tf = 1) of each "
        f"word in the same typical document (doc {doc}, {dl} tokens):",
        "",
        "| Term | df | TF-IDF | BM25 |",
        "|---|---:|---:|---:|",
    ]
    for t in (common, rare):
        p = Posting(doc, 1)
        lines.append(
            f"| `{t}` | {index.df(t):,} | {tfidf.score(t, p, index):.3f} "
            f"| {bm25.score(t, p, index):.3f} |"
        )
    top = search(index, f"{common} OR {rare}", bm25, 3)
    has_rare = [r.doc_id in set(index.doc_ids(rare)) for r in top]
    lines += [
        "",
        f"Query `{common} OR {rare}` with BM25: the top {len(top)} results "
        f"{'all contain' if all(has_rare) else 'mostly contain'} the rare word "
        f"({sum(has_rare)}/{len(top)}), although the common word matches "
        f"{index.df(common):,} documents.",
        "",
        "**2. Under BM25 the 20th repetition adds almost nothing.** "
        f"Score of `{common}` in doc {doc} if it appeared tf times:",
        "",
        "| tf | TF-IDF | BM25 | BM25 gain from the previous row |",
        "|---:|---:|---:|---:|",
    ]
    prev = 0.0
    for tf in (1, 2, 3, 5, 10, 19, 20):
        p = Posting(doc, tf)
        b, t = bm25.score(common, p, index), tfidf.score(common, p, index)
        lines.append(f"| {tf} | {t:.3f} | {b:.3f} | {b - prev:+.3f} |")
        prev = b
    gain_first = bm25.score(common, Posting(doc, 1), index)
    gain_20 = bm25.score(common, Posting(doc, 20), index) - bm25.score(
        common, Posting(doc, 19), index
    )
    lines += [
        "",
        f"The 20th occurrence adds {gain_20:.4f}, which is "
        f"{gain_20 / gain_first:.1%} of what the first one added "
        f"(k1 = {bm25.k1}: the score can never exceed idf x (k1 + 1)).",
        "",
    ]

    once = [p.doc_id for p in index[common] if p.tf == 1]
    short = min(once, key=index.doc_length)
    long = max(once, key=index.doc_length)
    lines += [
        "**3. A short document with one match outranks a long one with one match.** "
        f"Both contain `{common}` exactly once:",
        "",
        "| Document | Length (tokens) | TF-IDF | BM25 |",
        "|---|---:|---:|---:|",
    ]
    for d in (short, long):
        p = Posting(d, 1)
        t, b = tfidf.score(common, p, index), bm25.score(common, p, index)
        lines.append(
            f"| [{d}] {index.doc_meta[d].title[:50]} | {index.doc_length(d):,} "
            f"| {t:.3f} | {b:.3f} |"
        )
    lines += [
        "",
        "TF-IDF gives both the same score (it ignores length); BM25 ranks the "
        f"short one higher because of the length normalisation (b = {bm25.b}).",
    ]
    return lines


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(f"[{record.name}] {record.getMessage()}")


def trace(index_path: Path, data: Path | None) -> list[str]:
    handler = _Collect()
    loggers = [
        logging.getLogger(n) for n in ("findex.timed", "findex.cache", "findex.index")
    ]
    for lg in loggers:
        lg.addHandler(handler)
        lg.setLevel(logging.INFO)
        lg.propagate = False  # collect only, do not also print
    try:
        if data is not None:
            build_index(islice(iter_documents(data), 200))  # just for the log line
        with open_index(index_path) as index:
            search(index, "space shuttle")
            search(index, "space shuttle")  # same query again -> cache hit
            search(index, "space shuttle", TfIdf())  # other scorer, same ids
    finally:
        for lg in loggers:
            lg.removeHandler(handler)
            lg.propagate = True
    return ["```text", *handler.lines, "```"]


def demo(index: Index) -> list[str]:
    lines = [
        f"`{DEMO_QUERY}` parses to:",
        "",
        "```text",
        repr(parse(DEMO_QUERY)),
        "```",
        "",
    ]
    terms = parse(DEMO_QUERY).positive_terms()
    for rank, r in enumerate(search(index, DEMO_QUERY, BM25(), 5), start=1):
        text = read_document(index.doc_meta[r.doc_id].path)
        snippet = make_snippet(text, terms).replace("|", "\\|")
        lines.append(f"{rank}. **{r.score:.2f}** [{r.doc_id}] {r.title}  ")
        lines.append(f"   {snippet}")
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Lab 03 report.")
    parser.add_argument("index", type=Path, help="index built with --positions")
    parser.add_argument("--data", type=Path, default=None, help="corpus (build log)")
    parser.add_argument("--write-readme", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.ERROR)

    with open_index(args.index) as index:
        if not index.has_positions:
            sys.exit("rebuild the index with --positions (phrases need it)")
        part_sanity = sanity(index)
        part_eval = table(index, load_qrels())
        part_demo = demo(index)
    part_trace = trace(args.index, args.data)

    block = "\n".join(
        [
            START,
            "#### Ranking sanity checks (M2)",
            "",
            *part_sanity,
            "",
            "#### precision@5: TF-IDF vs BM25 (M4)",
            "",
            *part_eval,
            "",
            "#### @timed and lru_cache in the log (M4)",
            "",
            "Build of 200 documents, `open_index`, then the same query twice "
            "(second time: cache hit), then with the other scorer (same "
            "boolean part, so also a cache hit):",
            "",
            *part_trace,
            "",
            "#### Ranked search with a phrase and parentheses",
            "",
            *part_demo,
            END,
        ]
    )
    print(block)
    if args.write_readme:
        readme = Path("docs/lab-reports.md")
        text = readme.read_text(encoding="utf-8")
        if START not in text or END not in text:
            sys.exit("docs/lab-reports.md has no LAB3 markers")
        readme.write_text(
            text.split(START)[0] + block + text.split(END, 1)[1], encoding="utf-8"
        )
        print("\ndocs/lab-reports.md updated.")


if __name__ == "__main__":
    main()
