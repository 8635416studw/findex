"""Lab 08: the NumPy scorers must rank exactly like the loops of lab 03."""

import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from findex.block import found_in
from findex.corpus import Document
from findex.index import Index, Posting, build_index, convert
from findex.query import parse
from findex.rank import BM25, Scorer, TfIdf, search, search_loop, top_k
from findex.store import MAGIC, load, save

SCORERS: list[Scorer] = [BM25(), TfIdf(), BM25(k1=1.2, b=0.0)]
QUERIES = [
    "shuttle",
    "space",
    "nasa OR car",
    "space OR nasa OR car OR key",
    "the space shuttle",
    '"space shuttle"',
    '"space shuttle" (nasa OR launch)',
    '"clipper chip" OR moon',
    "nasa NOT shuttle",
    "NOT nasa",
    "NOT the",
    "zebra",
    "zebra OR київ",
    "(moon OR orbit) NOT zebra",
]


@pytest.mark.parametrize("scorer", SCORERS, ids=repr)
@pytest.mark.parametrize("query", QUERIES)
@pytest.mark.parametrize("k", [1, 3, 10])
def test_same_ranking_as_lab_03(
    small_index: Index, query: str, scorer: Scorer, k: int
) -> None:
    # == compares doc_id, title and the score to the last bit
    assert search(small_index, query, scorer, k) == search_loop(
        small_index, query, scorer, k
    )


# few words and short texts, so that equal scores are everywhere
WORDS = st.sampled_from("abcde")
TEXTS = st.lists(st.lists(WORDS, max_size=8).map(" ".join), min_size=1, max_size=20)
ATOMS = WORDS | st.lists(WORDS, min_size=2, max_size=3).map(
    lambda words: f'"{" ".join(words)}"'
)
TREES = st.recursive(
    ATOMS,
    lambda inner: (
        st.tuples(inner, inner).map(lambda ab: f"({ab[0]} {ab[1]})")
        | st.tuples(inner, inner).map(lambda ab: f"({ab[0]} OR {ab[1]})")
        | inner.map(lambda a: f"(NOT {a})")
    ),
    max_leaves=6,
)


def index_of(texts: list[str]) -> Index:
    documents = [Document(str(i), Path(f"{i}.txt"), t) for i, t in enumerate(texts)]
    return build_index(documents, "array", positions=True)


@settings(max_examples=200, deadline=None)
@given(TEXTS, TREES, st.sampled_from(SCORERS), st.integers(1, 25))
def test_same_ranking_for_any_corpus_and_query(
    texts: list[str], query: str, scorer: Scorer, k: int
) -> None:
    index = index_of(texts)
    assert search(index, query, scorer, k) == search_loop(index, query, scorer, k)
    # and the boolean part alone: masks against merged lists
    assert index.matching(query).tolist() == list(parse(query).evaluate(index))


def test_phrases_do_not_run_into_the_next_document() -> None:
    index = index_of(["x a", "b a b", "a", "b"])
    assert index.matching('"a b"').tolist() == [1]
    assert index.matching('"b a b"').tolist() == [1]


def test_phrase_without_positions_is_refused() -> None:
    index = build_index([Document("0", Path("0.txt"), "a b")], "array")
    with pytest.raises(ValueError, match="positions"):
        search(index, '"a b"')


def test_top_k_keeps_everybody_on_the_last_place() -> None:
    scores = np.array([1.0, 5.0, 3.0, 3.0, 0.0, 3.0])
    assert top_k(scores, 1).tolist() == [1]
    assert top_k(scores, 2).tolist() == [1, 2, 3, 5]
    assert top_k(scores, 4).tolist() == [1, 2, 3, 5]
    assert top_k(scores, 99).tolist() == [0, 1, 2, 3, 4, 5]


def test_found_in() -> None:
    numbers = np.array([2, 3, 9], dtype=np.int32)
    values = np.array([0, 2, 3, 4, 9, 10], dtype=np.int32)
    assert found_in(values, numbers).tolist() == [False, True, True, False, True, False]
    assert not found_in(values, numbers[:0]).any()


# ---------------- the block of postings ----------------


@pytest.mark.parametrize("representation", ["plain", "slots", "array", "numpy"])
def test_every_representation_gives_the_same_arrays(representation: str) -> None:
    built = "array" if representation == "numpy" else representation
    docs = [Document(str(i), Path(f"{i}.txt"), "a b a" + " c" * i) for i in range(4)]
    index = build_index(docs, built, positions=True)  # type: ignore[arg-type]  # str
    index = convert(index, "numpy") if representation == "numpy" else index
    ids, tfs, positions = index.arrays("a")
    assert ids.dtype == tfs.dtype == positions.dtype == index.doc_len.dtype == np.int32
    assert ids.tolist() == [0, 1, 2, 3]
    assert tfs.tolist() == [2, 2, 2, 2]
    assert positions.tolist() == [0, 2] * 4
    assert index.doc_len.tolist() == [3, 4, 5, 6]
    assert index.df("a") == 4
    assert [len(part) for part in index.arrays("zebra")] == [0, 0, 0]


def test_postings_are_views_not_copies(small_index: Index) -> None:
    for part in small_index.arrays("shuttle"):
        assert np.shares_memory(part, small_index.block.data)


def test_a_cached_result_cannot_be_changed(small_index: Index) -> None:
    ids = small_index.matching("shuttle")
    assert small_index.matching("shuttle") is ids
    with pytest.raises(ValueError):
        ids[0] = 99


# ---------------- the same block, left in its file ----------------


def test_memory_mapped_index_answers_the_same(index_file: Path) -> None:
    whole, mapped = load(index_file), load(index_file, mmap=True)
    assert isinstance(mapped.block.data, np.memmap)
    assert mapped == whole
    for query in QUERIES:
        assert search(mapped, query) == search(whole, query)
    mapped.close()
    index_file.write_bytes(index_file.read_bytes())  # closed: free to be replaced


def test_files_from_the_earlier_labs_still_load(
    index_file: Path, tmp_path: Path
) -> None:
    """Their numbers may start at any byte; new files pad the header."""
    data = index_file.read_bytes()
    length = int.from_bytes(data[8:16], "little")
    header, numbers = data[16 : 16 + length].rstrip(), data[16 + length :]
    header += b" " * (3 - (len(header) % 4))  # never a multiple of 4
    old = tmp_path / "old.bin"
    old.write_bytes(MAGIC + len(header).to_bytes(8, "little") + header + numbers)
    index = load(old, mmap=True)
    assert index.block.data.flags.aligned
    assert index == load(index_file)
    index.close()


def test_a_lab_02_file_without_positions_loads(tmp_path: Path) -> None:
    header = {
        "n_docs": 2,
        "doc_lengths": [2, 1],
        "doc_meta": [["0.txt", "zero"], ["1.txt", "one"]],
        "terms": [["a", 0, 2], ["b", 4, 1]],
    }
    text = json.dumps(header).encode()
    numbers = np.array([0, 1, 1, 1, 0, 1], dtype="<i4").tobytes()
    old = tmp_path / "v1.bin"
    old.write_bytes(MAGIC + len(text).to_bytes(8, "little") + text + numbers)
    index = load(old)
    assert not index.has_positions
    assert index["a"] == [Posting(0, 1), Posting(1, 1)]
    assert index["b"] == [Posting(0, 1)]


def test_saving_a_loaded_index_gives_the_same_file(
    index_file: Path, tmp_path: Path
) -> None:
    save(load(index_file), tmp_path / "again.bin")
    assert (tmp_path / "again.bin").read_bytes() == index_file.read_bytes()


def test_an_empty_index_can_be_saved_and_mapped(tmp_path: Path) -> None:
    save(build_index([], "array"), tmp_path / "empty.bin")
    index = load(tmp_path / "empty.bin", mmap=True)
    assert index.num_docs == 0
    assert search(index, "anything") == []
