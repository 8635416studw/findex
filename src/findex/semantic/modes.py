"""One question, three ways to look for the answer.

    keyword   the query language of lab 03, ranked by BM25 or TF-IDF
    semantic  the documents whose text is closest in meaning
    hybrid    both rankings, fused with Reciprocal Rank Fusion

Keyword search is exact and blind to synonyms; semantic search is the reverse.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from findex.index import Index
from findex.query import And, Mask, Node, Not, QuerySyntaxError, parse
from findex.rank import Scorer, search
from findex.semantic.model import Embedder
from findex.semantic.vectors import Match, Matrix, Vectors, load_vectors

Mode = Literal["keyword", "semantic", "hybrid"]
MODES: tuple[Mode, ...] = ("keyword", "semantic", "hybrid")
POOL = 100  # how many documents each ranking brings to semantic and hybrid
RRF_K = 60  # the usual value: makes places 1 and 2 nearly equal


class QueryEmbedder(Protocol):
    """All that a search needs from a model. The tests use a tiny fake one."""

    def embed_query(self, text: str) -> Matrix: ...


@dataclass(frozen=True, slots=True)
class Semantic:
    """The vectors of a corpus and the model that made them."""

    vectors: Vectors
    embedder: QueryEmbedder


@dataclass(frozen=True, slots=True)
class Hit:
    doc_id: int
    score: float  # BM25 or TF-IDF, cosine similarity, or the RRF sum
    keyword_rank: int | None = None  # its place in that ranking, from 1
    semantic_rank: int | None = None
    passage: tuple[int, int] | None = None  # the closest chunk, in characters


def load_semantic(index: Index, index_path: Path, model_root: Path) -> Semantic:
    vectors = load_vectors(index, index_path)
    return Semantic(vectors, Embedder(model_root / vectors.model))


def find(
    index: Index,
    query: str,
    mode: Mode = "keyword",
    scorer: Scorer | None = None,
    k: int = 10,
    semantic: Semantic | None = None,
    skip: int = 0,
) -> tuple[int, list[Hit]]:
    """(how many documents were ranked, places skip+1 ... skip+k of them)."""
    if mode == "keyword":
        total = len(index.matching(query))
        results = search(index, query, scorer, skip + k)[skip:] if skip < total else []
        return total, [
            Hit(r.doc_id, r.score, n) for n, r in enumerate(results, 1 + skip)
        ]
    if semantic is None:
        raise ValueError(f"{mode} search needs vectors: run `findex embed` first")
    matches = nearest(index, semantic, query)
    if mode == "semantic":
        hits = [
            Hit(m.doc_id, m.similarity, None, rank, (m.start, m.end))
            for rank, m in enumerate(matches, 1)
        ]
    else:
        by_words = [r.doc_id for r in search(index, query, scorer, POOL)]
        by_meaning = {m.doc_id: m for m in matches}
        hits = [
            Hit(
                doc_id,
                score,
                keyword_rank,
                semantic_rank,
                (m.start, m.end) if (m := by_meaning.get(doc_id)) else None,
            )
            for doc_id, score, (keyword_rank, semantic_rank) in fuse(
                by_words, list(by_meaning)
            )
        ]
    return len(hits), hits[skip : skip + k]


def fuse(
    *rankings: Sequence[int],
) -> list[tuple[int, float, tuple[int | None, ...]]]:
    """Reciprocal Rank Fusion: every list gives a document 1 / (60 + its place).

    Only places are used, never scores: a BM25 of 25 and a cosine of 0.6 are on
    different scales, but "third in the list" means the same in both.
    Returns (doc_id, sum, its place in each ranking), the best first.
    """
    points: defaultdict[int, float] = defaultdict(float)
    places: defaultdict[int, list[int | None]] = defaultdict(
        lambda: [None] * len(rankings)
    )
    for number, ranking in enumerate(rankings):
        for place, doc_id in enumerate(ranking, start=1):
            points[doc_id] += 1 / (RRF_K + place)
            places[doc_id][number] = place
    # sorted() is stable: equal sums keep the order of the first ranking
    best = sorted(points.items(), key=lambda item: item[1], reverse=True)
    return [(doc_id, score, tuple(places[doc_id])) for doc_id, score in best]


def nearest(index: Index, semantic: Semantic, query: str) -> list[Match]:
    """The POOL documents closest in meaning, without those ruled out by NOT."""
    text, ruled_out = understand(index, query)
    vector = semantic.embedder.embed_query(text)
    matches = semantic.vectors.nearest(vector, POOL, ruled_out)
    return matches


_QUERY_LANGUAGE = re.compile(r'["()]|\b(?:AND|OR|NOT)\b')


def understand(index: Index, query: str) -> tuple[str, Mask | None]:
    """(the text to embed, documents that must not be found).

    A question goes to the model as it was typed. Operators would mean nothing to
    it, so from `"space shuttle" OR nasa NOT russian` it gets `space shuttle nasa`,
    and the documents with "russian" are filtered out like in keyword search.
    """
    if not _QUERY_LANGUAGE.search(query):
        return query, None
    try:
        tree = parse(query)
    except QuerySyntaxError:  # a stray bracket in a question is not an error here
        return query, None
    text = " ".join(tree.positive_terms())
    if not text:
        raise QuerySyntaxError("search by meaning needs a word that is not after NOT")
    return text, excluded(tree, index)


def excluded(node: Node, index: Index) -> Mask:
    """`a NOT b` rules out every document with b."""
    if isinstance(node, Not):
        return node.child.mask(index)
    if isinstance(node, And):
        return excluded(node.left, index) | excluded(node.right, index)
    return np.zeros(index.num_docs, dtype=np.bool_)
