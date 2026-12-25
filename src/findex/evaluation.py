"""Lab 03, M4: precision@5 for TF-IDF vs BM25 on 10 labelled queries.

qrels.json holds the 10 queries. For each query a document counts as relevant
  * if its path is listed in "relevant" (hand labels, made with --label), or
  * when "relevant" is empty: if the post belongs to the newsgroup in "group"
    (20 Newsgroups posts were filed into a topic group by their human authors,
    so the group is a ready-made human label for "is this about the topic").

    uv run python -m findex.evaluation index.bin            # print the table
    uv run python -m findex.evaluation index.bin --label    # hand-label top-5s

precision@5 = (relevant documents among the top 5) / 5
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

from findex.index import Index, open_index
from findex.rank import BM25, Scorer, TfIdf, search

QRELS = Path("qrels.json")
K = 5


def norm_path(path: str) -> str:
    """Same spelling on Windows and Linux: forward slashes, from 'data/' on."""
    p = path.replace("\\", "/")
    i = p.find("data/")
    return p[i:] if i >= 0 else p


def group_of(path: str) -> str:
    """data/20news/train/sci.space/60804.txt -> sci.space"""
    parts = re.split(r"[\\/]", path)
    return parts[-2] if len(parts) >= 2 else ""


@dataclass
class Judgement:
    query: str
    group: str
    relevant: list[str]

    def is_relevant(self, path: str) -> bool:
        if self.relevant:
            return norm_path(path) in self.relevant
        return group_of(path) == self.group


def load_qrels(path: Path = QRELS) -> list[Judgement]:
    return [Judgement(**q) for q in json.loads(path.read_text(encoding="utf-8"))]


def precision_at_k(index: Index, j: Judgement, scorer: Scorer, k: int = K) -> float:
    results = search(index, j.query, scorer, k)
    good = sum(j.is_relevant(index.doc_meta[r.doc_id].path) for r in results)
    return good / k  # missing results count as not relevant


def table(index: Index, qrels: list[Judgement]) -> list[str]:
    tfidf, bm25 = TfIdf(), BM25()
    rows: list[str] = []
    sums = [0.0, 0.0]
    for j in qrels:
        p_t = precision_at_k(index, j, tfidf)
        p_b = precision_at_k(index, j, bm25)
        sums[0] += p_t
        sums[1] += p_b
        how = "hand" if j.relevant else f"group `{j.group}`"
        rows.append(f"| `{j.query}` | {how} | {p_t:.1f} | {p_b:.1f} |")
    n = len(qrels)
    return [
        "| Query | Relevant = | P@5 TF-IDF | P@5 BM25 |",
        "|---|---|---:|---:|",
        *rows,
        f"| **mean** | | **{sums[0] / n:.2f}** | **{sums[1] / n:.2f}** |",
    ]


def label(index: Index, qrels: list[Judgement], path: Path) -> None:
    """Show the union of both top-5 lists and ask y/n for each document."""
    from findex.query import parse
    from findex.snippets import make_snippet, read_document

    out: list[dict[str, object]] = []
    for j in qrels:
        seen: dict[int, None] = {}
        for scorer in (TfIdf(), BM25()):
            for r in search(index, j.query, scorer, K):
                seen[r.doc_id] = None
        terms = parse(j.query).positive_terms()
        print(f"\n=== {j.query}")
        relevant: list[str] = []
        for doc_id in seen:
            meta = index.doc_meta[doc_id]
            print(f"\n[{doc_id}] {meta.title}\n  {meta.path}")
            print("  " + make_snippet(read_document(meta.path), terms))
            if input("  relevant? [y/N] ").strip().lower().startswith("y"):
                relevant.append(norm_path(meta.path))
        out.append({"query": j.query, "group": j.group, "relevant": relevant})
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(f"\nsaved {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="precision@5, TF-IDF vs BM25")
    parser.add_argument("index", type=Path)
    parser.add_argument("--qrels", type=Path, default=QRELS)
    parser.add_argument("--label", action="store_true", help="hand-label results")
    args = parser.parse_args(argv)
    qrels = load_qrels(args.qrels)
    with open_index(args.index) as index:
        if args.label:
            label(index, qrels, args.qrels)
        else:
            print("\n".join(table(index, qrels)))


if __name__ == "__main__":
    main()
