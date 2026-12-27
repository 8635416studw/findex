"""Ranked search with swappable scorers (lab 03), in NumPy (lab 08).

A Scorer turns one term of a query into points for documents. TfIdf and BM25
are small frozen dataclasses (so they have a repr, compare by value and are
hashable) and each knows its formula in two forms:

    score(term, posting, index)  one document, in plain Python (lab 03)
    score_all(term, index)       every document of the term at once (lab 08)

    TF-IDF:  (1 + log tf) * log(N / df)
    BM25:    idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
             idf = log(1 + (N - df + 0.5) / (df + 0.5))   # never negative

N = number of documents, df = documents containing the term,
dl = this document's length, avgdl = average document length.

search() uses score_all. search_loop() is the lab 03 search, unchanged: it is
the reference in the tests (same documents, same order, same scores to the last
bit) and the "before" column in the README.
"""

from __future__ import annotations

import functools
import heapq
import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from operator import itemgetter
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from findex.block import Ints, found_in
from findex.index import Index, Posting
from findex.query import parse
from findex.timing import timed

log = logging.getLogger("findex.cache")

Floats = NDArray[np.float64]


class Scorer(Protocol):
    """Anything with these methods is a scorer: TfIdf and BM25 do not inherit
    from Scorer, pyright checks that their methods match (structural typing,
    "duck typing" checked before the program runs)."""

    def score(self, term: str, posting: Posting, index: Index) -> float: ...

    def score_all(self, term: str, index: Index) -> Floats: ...


ScorerName = Literal["bm25", "tfidf"]


@dataclass(frozen=True)
class TfIdf:
    def score(self, term: str, posting: Posting, index: Index) -> float:
        df = index.df(term)
        if df == 0 or posting.tf == 0:
            return 0.0
        return (1 + math.log(posting.tf)) * math.log(index.num_docs / df)

    def score_all(self, term: str, index: Index) -> Floats:
        _, tfs, _ = index.arrays(term)
        # tf is a small whole number, so 1 + log(tf) is looked up in a table
        damped = log_table(int(tfs.max()).bit_length())[tfs]
        return damped * math.log(index.num_docs / len(tfs))

    def __call__(self, term: str, posting: Posting, index: Index) -> float:
        return self.score(term, posting, index)


@functools.lru_cache
def log_table(bits: int) -> Floats:
    """table[tf] = 1 + log(tf) for every tf below 2**bits.

    math.log and not np.log: the two may differ in the last bit, and then two
    equal documents could change places.
    """
    return np.array([0.0, *(1 + math.log(tf) for tf in range(1, 2**bits))])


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

    def score_all(self, term: str, index: Index) -> Floats:
        """The same formula: here tfs and norm are arrays, one value per document."""
        ids, tfs, _ = index.arrays(term)
        norm = 1 - self.b + self.b * index.doc_len[ids] / index.avg_doc_length
        return self.idf(term, index) * tfs * (self.k1 + 1) / (tfs + self.k1 * norm)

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


# ---------------- lab 08: whole arrays ----------------


@timed
def search(
    index: Index, query: str, scorer: Scorer | None = None, k: int = 10
) -> list[SearchResult]:
    """Boolean filter (cached), one array expression per term, top k."""
    scorer = scorer or BM25()
    hits_before = index.matching.cache_info().hits
    ids = index.matching(query)  # lru_cache: query -> array of doc_ids
    if index.matching.cache_info().hits > hits_before:
        log.info("cache hit for %r (%d docs)", query, len(ids))
    else:
        log.info("cache miss for %r (%d docs)", query, len(ids))

    # each term once, and only terms the index knows
    terms = [t for t in dict.fromkeys(parse(query).positive_terms()) if t in index]
    scores = np.zeros(index.num_docs)
    for term in terms:
        # a document is at most once in a postings list, so += is safe here
        scores[index.arrays(term)[0]] += scorer.score_all(term, index)

    best = best_first(ids, scores[ids], [index.arrays(t)[0] for t in terms], k)
    return [
        SearchResult(d, s, index.doc_meta[d].title)
        for d, s in zip(best.tolist(), scores[best].tolist(), strict=True)
    ]


def top_k(scores: NDArray[np.floating], k: int) -> NDArray[np.intp]:
    """Where the k largest scores are, in no particular order. If the k-th place
    is shared, everybody on it is included, so there can be more than k.

    argpartition only makes sure that the k largest end up in the last k places:
    O(n). A full argsort would also order the thousands that nobody looks at.
    """
    if k >= len(scores):
        return np.arange(len(scores))
    kth_best = scores[np.argpartition(scores, -k)[-k]]
    return np.flatnonzero(scores >= kth_best)


def best_first(ids: Ints, scores: Floats, found_by: list[Ints], k: int) -> Ints:
    """The k best documents in the order of lab 03.

    Equal scores need a rule too. Lab 03 kept them in the order its dict was
    filled: the documents of the first term, then those that only the second
    term found, and so on; inside one term by doc_id.
    """
    top = top_k(scores, k)
    ids, scores = ids[top], scores[top]
    first_term = np.full(len(ids), len(found_by))
    for number, term_ids in reversed(list(enumerate(found_by))):
        first_term[found_in(ids, term_ids)] = number
    return ids[np.lexsort((ids, first_term, -scores))][:k]


# ---------------- lab 03: one document at a time ----------------


def search_loop(
    index: Index, query: str, scorer: Scorer | None = None, k: int = 10
) -> list[SearchResult]:
    """Boolean filter (cached) + score accumulation + top-k with a heap."""
    scorer = scorer or BM25()
    node = parse(query)
    ids = index.matching_ids(query)  # lru_cache: query -> tuple of doc_ids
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
