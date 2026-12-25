"""Index build and search on the shared fixture corpus from conftest.py."""

import pytest

from findex.index import Index
from findex.query import parse
from findex.rank import BM25, TfIdf, search


def test_all_documents_indexed(small_index: Index) -> None:
    assert small_index.num_docs == 6
    assert small_index.has_positions


def test_postings_sorted_for_every_term(small_index: Index) -> None:
    for term in small_index:
        ids = list(small_index.doc_ids(term))
        assert ids == sorted(set(ids))


def test_titles_come_from_subject_lines(small_index: Index) -> None:
    titles = {meta.title for meta in small_index.doc_meta.values()}
    assert {"Shuttle launch", "Engine oil", "Clipper chip"} <= titles


def test_unicode_word_is_searchable(small_index: Index) -> None:
    assert "київ" in small_index
    assert len(small_index.doc_ids("київ")) == 1


@pytest.mark.parametrize("scorer", [TfIdf(), BM25()])
def test_best_hit_for_shuttle(small_index: Index, scorer: TfIdf | BM25) -> None:
    results = search(small_index, "shuttle", scorer, k=3)
    assert small_index.doc_meta[results[0].doc_id].title == "Shuttle launch"


def test_phrase_and_parentheses(small_index: Index) -> None:
    ids = list(parse('"space shuttle" (nasa OR launch)').evaluate(small_index))
    titles = [small_index.doc_meta[d].title for d in ids]
    assert titles == ["Shuttle launch"]


def test_not_excludes(small_index: Index) -> None:
    ids = parse("nasa NOT shuttle").evaluate(small_index)
    assert [small_index.doc_meta[d].title for d in ids] == []
    ids = parse("space NOT shuttle").evaluate(small_index)
    assert [small_index.doc_meta[d].title for d in ids] == ["Orbit"]
