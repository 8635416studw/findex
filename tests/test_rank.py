import logging
from pathlib import Path

import pytest

from findex.corpus import Document
from findex.index import Posting, build_index
from findex.rank import BM25, SearchResult, TfIdf, search

DOCS = (
    ["common word here"] * 8
    + ["common rare"]  # 8
    + ["common " + "filler " * 200]  # 9: long, one match
    + ["common tiny"]  # 10: short, one match
)


@pytest.fixture
def index():
    return build_index(
        (Document(str(i), Path(f"{i}.txt"), t) for i, t in enumerate(DOCS)),
        "array",
        positions=True,
    )


@pytest.mark.parametrize("scorer", [TfIdf(), BM25()])
def test_rare_term_scores_higher(index, scorer):
    p = Posting(8, 1)
    assert scorer.score("rare", p, index) > scorer.score("common", p, index)


def test_bm25_twentieth_repetition_adds_little(index):
    bm25 = BM25()
    s = [bm25.score("word", Posting(0, tf), index) for tf in (1, 19, 20)]
    assert s[2] - s[1] < 0.02 * s[0]


def test_bm25_prefers_short_document(index):
    bm25 = BM25()
    short = bm25.score("tiny", Posting(10, 1), index)
    assert bm25.score("common", Posting(10, 1), index) > bm25.score(
        "common", Posting(9, 1), index
    )
    assert short > 0


def test_tfidf_ignores_length(index):
    t = TfIdf()
    assert t.score("word", Posting(10, 1), index) == t.score(
        "word", Posting(9, 1), index
    )


def test_scorers_are_interchangeable_and_callable(index):
    for scorer in (TfIdf(), BM25(k1=1.2, b=0.5)):
        assert scorer("rare", Posting(8, 1), index) == scorer.score(
            "rare", Posting(8, 1), index
        )
        results = search(index, "rare OR tiny", scorer, k=2)
        assert {r.doc_id for r in results} == {8, 10}


def test_top_k_and_order(index):
    results = search(index, "common", BM25(), k=3)
    assert len(results) == 3
    assert results[0].doc_id in {8, 10}  # the two shortest documents
    assert [r.score for r in results] == sorted(
        (r.score for r in results), reverse=True
    )
    assert SearchResult(1, 0.5, "a") < SearchResult(2, 0.1, "b")  # order=True


def test_not_only_query_returns_matches(index):
    results = search(index, "NOT common", BM25(), k=5)
    assert results == []  # every document has "common"
    assert [r.doc_id for r in search(index, "NOT rare", k=3)] == [0, 1, 2]


def test_cache_hit_is_logged(index, caplog):
    with caplog.at_level(logging.INFO):
        search(index, "rare")
        search(index, "rare")
    messages = [r.getMessage() for r in caplog.records]
    assert any("cache miss" in m for m in messages)
    assert any("cache hit" in m for m in messages)
    assert any(m.startswith("search took") for m in messages)
