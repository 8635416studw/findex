import dataclasses
from pathlib import Path

import pytest

from findex.corpus import Document
from findex.index import DocMeta, Posting, build_index, convert, make_title

DOCS = [
    "Subject: Space\n\nNASA launches a shuttle. The shuttle is big.",
    "Subject: Cars\n\nA fast car and a slow car.",
    "Subject: Both\n\nThe shuttle and the car.",
]


def docs():
    return (Document(f"d{i}", Path(f"d{i}.txt"), t) for i, t in enumerate(DOCS))


def test_posting_is_frozen_hashable_slotted():
    p = Posting(1, 2)
    assert {p, Posting(1, 2)} == {p}  # equal -> same hash -> one set element
    assert not hasattr(p, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        # type: ignore reason: assigning to a frozen field on purpose
        p.tf = 5  # type: ignore[misc]


def test_docmeta_is_frozen_hashable_slotted():
    m = DocMeta("a.txt", "A")
    assert hash(m) == hash(DocMeta("a.txt", "A"))
    assert not hasattr(m, "__dict__")


def test_postings_sorted_and_counted():
    index = build_index(docs())
    assert index.doc_ids("shuttle") == [0, 2]
    assert index.tfs("shuttle") == [2, 1]
    assert index.doc_ids("car") == [1, 2]
    assert index.doc_ids("nothing") == ()
    for term in index.postings:
        ids = list(index.doc_ids(term))
        assert ids == sorted(ids)


def test_lengths_and_titles():
    index = build_index(docs())
    assert index.n_docs == 3
    assert index.doc_meta[0].title == "Space"
    assert index.doc_lengths[1] == 9  # subject cars a fast car and a slow car


@pytest.mark.parametrize("rep", ["plain", "slots", "array"])
def test_representations_agree(rep):
    base = build_index(docs(), "slots")
    other = build_index(docs(), rep)
    for term in base.postings:
        assert list(other.doc_ids(term)) == list(base.doc_ids(term))
        assert list(other.tfs(term)) == list(base.tfs(term))
    assert list(convert(other, "slots").doc_ids("car")) == [1, 2]


def test_positions_flag():
    index = build_index(docs(), positions=True)
    first = index.postings["shuttle"][0]
    assert first.positions == (5, 7)  # subject space nasa launches a SHUTTLE ...


def test_title_fallback():
    assert make_title("\n\nHello world\nmore", Path("x.txt")) == "Hello world"
    assert make_title("", Path("x.txt")) == "x.txt"
