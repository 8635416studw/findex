"""Lab 03, M2: ranked search with swappable scorers.

A Scorer is anything with  score(term, posting, index) -> float.
TfIdf and BM25 are both small frozen dataclasses (so they have a repr, compare
by value and are hashable) and can also be called like functions.

    TF-IDF:  (1 + log tf) * log(N / df)
    BM25:    idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
             idf = log(1 + (N - df + 0.5) / (df + 0.5))   # never negative

N = number of documents, df = documents containing the term,
dl = this document's length, avgdl = average document length.
"""

from __future__ import annotations

import heapq
import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from operator import itemgetter
from typing import Literal, Protocol

from findex.index import Index, Posting
from findex.query import parse
from findex.timing import timed

log = logging.getLogger("findex.cache")


class Scorer(Protocol):
    """Anything with this method is a scorer: TfIdf and BM25 do not inherit
    from Scorer, pyright checks that their `score` methods match (structural
    typing, "duck typing" checked before the program runs)."""

    def score(self, term: str, posting: Posting, index: Index) -> float: ...


ScorerName = Literal["bm25", "tfidf"]


@dataclass(frozen=True)
class TfIdf:
    def score(self, term: str, posting: Posting, index: Index) -> float:
        df = index.df(term)
        if df == 0 or posting.tf == 0:
            return 0.0
        return (1 + math.log(posting.tf)) * math.log(index.num_docs / df)

    def __call__(self, term: str, posting: Posting, index: Index) -> float:
        return self.score(term, posting, index)


@dataclass(frozen=True)
class BM25:
    k1: float = 1.5  # how fast repeated words stop adding score
    b: float = 0.75  # how strongly long documents are penalised (0 = not at all)

    def idf(self, term: str, index: Index) -> float:
        n, df = index.num_docs, index.df(term)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def score(self, term: str, posting: Posting, index: Index) -> float:
        tf = posting.tf
        norm = (
            1
            - self.b
            + self.b * index.doc_length(posting.doc_id) / index.avg_doc_length
        )
        return self.idf(term, index) * tf * (self.k1 + 1) / (tf + self.k1 * norm)

    def __call__(self, term: str, posting: Posting, index: Index) -> float:
        return self.score(term, posting, index)


SCORERS: dict[ScorerName, Scorer] = {"bm25": BM25(), "tfidf": TfIdf()}


def get_scorer(name: ScorerName) -> Scorer:
    return SCORERS[name]


@dataclass(frozen=True, order=True)
class SearchResult:
    doc_id: int
    score: float
    title: str


@timed
def search(
    index: Index, query: str, scorer: Scorer | None = None, k: int = 10
) -> list[SearchResult]:
    """Boolean filter (cached) + score accumulation + top-k with a heap."""
    scorer = scorer or BM25()
    node = parse(query)

    hits_before = index.matching_ids.cache_info().hits
    ids = index.matching_ids(query)  # lru_cache: query -> tuple of doc_ids
    if index.matching_ids.cache_info().hits > hits_before:
        log.info("cache hit for %r (%d docs)", query, len(ids))
    else:
        log.info("cache miss for %r (%d docs)", query, len(ids))

    candidates = set(ids)
    scores: defaultdict[int, float] = defaultdict(float)
    for term in dict.fromkeys(node.positive_terms()):  # each term once
        if term not in index:
            continue
        for posting in index[term]:
            if posting.doc_id in candidates:
                scores[posting.doc_id] += scorer.score(term, posting, index)

    # O(n log k) instead of sorting all n scored documents
    top = heapq.nlargest(k, scores.items(), key=itemgetter(1))
    if len(top) < k:  # e.g. "NOT spam": matches that no positive term scored
        top += [(d, 0.0) for d in ids if d not in scores][: k - len(top)]
    return [SearchResult(d, s, index.doc_meta[d].title) for d, s in top]
