"""Hypothesis properties: rules that must hold for ANY input, not one example.

When a property fails, Hypothesis "shrinks" the input: it keeps simplifying
the failing case until it finds the smallest one that still fails, so the
report shows e.g. a=[0], b=[0] instead of two random lists of 50 numbers.
"""

import tempfile
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from findex.corpus import Document
from findex.index import build_index
from findex.search import difference, intersect, union
from findex.store import load, save
from findex.tokenize import (
    find_terms,
    token_list,
    tokenize,
    tokenize_with_offsets,
)

WORDS = st.sampled_from(
    ["space", "shuttle", "nasa", "car", "київ", "café", "don't", "e-mail", "2024"]
)
TEXTS = st.lists(st.lists(WORDS, max_size=10).map(" ".join), min_size=1, max_size=12)
SORTED_IDS = st.lists(st.integers(0, 300), max_size=60).map(lambda xs: sorted(set(xs)))


def as_documents(texts: list[str]) -> list[Document]:
    return [Document(str(i), Path(f"{i}.txt"), t) for i, t in enumerate(texts)]


@settings(max_examples=40, deadline=None)
@given(TEXTS, st.sampled_from(["binary", "pickle"]), st.booleans())
def test_load_of_save_is_the_same_index(
    texts: list[str], fmt: str, positions: bool
) -> None:
    index = build_index(as_documents(texts), "array", positions)
    # no tmp_path here: Hypothesis runs the body many times per test
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "index.bin"
        save(index, path, fmt)  # type: ignore[arg-type]  # str from the strategy
        loaded = load(path)
    assert loaded == index
    for term in index:
        assert loaded[term] == index[term]  # Postings incl. positions


@settings(deadline=None)
@given(TEXTS, st.sampled_from(["plain", "slots", "array"]))
def test_postings_are_always_sorted_and_unique(texts: list[str], rep: str) -> None:
    index = build_index(as_documents(texts), rep)  # type: ignore[arg-type]  # str
    for term in index:
        ids = list(index.doc_ids(term))
        assert ids == sorted(set(ids))


@given(SORTED_IDS, SORTED_IDS)
def test_merges_agree_with_python_sets(a: list[int], b: list[int]) -> None:
    assert intersect(a, b) == sorted(set(a) & set(b))
    assert union(a, b) == sorted(set(a) | set(b))
    assert difference(a, b) == sorted(set(a) - set(b))


# a long sorted list described by three small numbers (start, step, length):
# cheap for Hypothesis to generate and to shrink
LONG_IDS = st.builds(
    lambda start, step, n: list(range(start, start + step * n, step)),
    st.integers(0, 50),
    st.integers(1, 9),
    st.integers(100, 400),
)


@given(
    st.lists(st.integers(0, 50), max_size=4).map(lambda xs: sorted(set(xs))),
    LONG_IDS,
)
def test_skewed_intersection_agrees_with_sets(small: list[int], big: list[int]) -> None:
    # one list far shorter than the other: intersect() switches to bisect
    assert intersect(small, big) == sorted(set(small) & set(big))
    assert intersect(big, small) == sorted(set(small) & set(big))


@given(st.text())
def test_tokens_never_contain_spaces_or_edge_punctuation(text: str) -> None:
    for token in tokenize(text):
        assert token
        assert not any(ch.isspace() for ch in token)
        assert token[0] not in "'-"
        assert token[-1] not in "'-"


# letters, digits, joiners and marks around which the tokenizer has rules
TRICKY = st.text(alphabet="aBß9'’ʼ-_ .\n\u0301їЇ日")


@given(st.text() | TRICKY)
def test_token_list_is_tokenize_all_at_once(text: str) -> None:
    assert token_list(text) == list(tokenize(text))


@given(TRICKY, TRICKY)
def test_find_terms_finds_exactly_the_whole_words(text: str, words: str) -> None:
    # half of the terms come from the text itself, so there is something to find
    terms = frozenset([*tokenize(words), *list(tokenize(text))[::2]])
    assert list(find_terms(text, terms)) == [
        (token, start, end)
        for token, start, end in tokenize_with_offsets(text)
        if token in terms
    ]
