import pickle
from pathlib import Path

import pytest

from findex.corpus import Document
from findex.index import build_index
from findex.search import evaluate
from findex.store import MAGIC, load, save

DOCS = ["space shuttle", "car", "Київ space", "п'ять car car"]


@pytest.fixture
def index():
    return build_index(
        Document(str(i), Path(f"{i}.txt"), t) for i, t in enumerate(DOCS)
    )


@pytest.mark.parametrize("name", ["index.pkl", "index.bin"])
def test_roundtrip(tmp_path, index, name):
    path = tmp_path / name
    save(index, path)
    loaded = load(path)
    assert loaded.n_docs == index.n_docs
    assert loaded.doc_meta == index.doc_meta
    assert loaded.doc_lengths == index.doc_lengths
    for term in index.postings:
        assert list(loaded.doc_ids(term)) == list(index.doc_ids(term))
        assert list(loaded.tfs(term)) == list(index.tfs(term))
    assert evaluate(loaded, "space") == [0, 2]
    assert evaluate(loaded, "київ") == [2]


def test_binary_has_magic(tmp_path, index):
    save(index, tmp_path / "i.bin")
    assert (tmp_path / "i.bin").read_bytes().startswith(MAGIC)


@pytest.mark.parametrize("rep", ["slots", "array"])
def test_binary_keeps_positions(tmp_path, rep):
    docs = [Document("0", Path("0.txt"), "a b a"), Document("1", Path("1.txt"), "b a")]
    idx = build_index(docs, rep, positions=True)
    save(idx, tmp_path / "i.bin")
    loaded = load(tmp_path / "i.bin")
    assert loaded.has_positions
    assert loaded["a"] == idx["a"]  # same Posting objects, positions included
    assert loaded["a"][0].positions == (0, 2)


def test_pickle_of_something_else_is_rejected(tmp_path):
    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps({"not": "an index"}))
    with pytest.raises(TypeError):
        load(path)
