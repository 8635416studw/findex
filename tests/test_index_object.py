import pickle
from pathlib import Path

import pytest

from findex.corpus import Document
from findex.index import Index, Posting, build_index, open_index
from findex.store import save

DOCS = ["python is great", "java and python", "short", "Python python PYTHON"]


def docs():
    return (Document(str(i), Path(f"{i}.txt"), t) for i, t in enumerate(DOCS))


@pytest.fixture(params=["plain", "slots", "array"])
def index(request):
    return build_index(docs(), request.param, positions=request.param != "plain")


def test_container_protocol(index):
    assert "python" in index
    assert "ruby" not in index
    assert len(index) == len(set(" ".join(DOCS).lower().split()))  # terms
    assert sorted(index) == sorted(index.keys())
    assert [p.doc_id for p in index["python"]] == [0, 1, 3]
    assert index["python"][2].tf == 3
    with pytest.raises(KeyError):
        index["ruby"]
    assert index.get("ruby") is None


def test_stats(index):
    assert index.num_docs == 4
    assert index.df("python") == 3
    assert index.doc_length(1) == 3
    assert index.avg_doc_length == pytest.approx((3 + 3 + 1 + 3) / 4)
    assert "avg_doc_length" in vars(index)  # cached after first use
    assert bool(index)


def test_repr_and_eq(index):
    assert repr(index).startswith("Index(num_docs=4,")
    other = build_index(docs(), "slots")
    assert index == other  # same postings, different representation
    assert (index == "not an index") is False  # NotImplemented -> False
    with pytest.raises(TypeError):
        hash(index)


def test_empty_index_is_falsy():
    assert not build_index([])


def test_call_runs_ranked_search(index):
    results = index("python")
    assert results[0].doc_id == 3  # three occurrences
    assert {r.doc_id for r in results} == {0, 1, 3}


def test_pickle_roundtrip_recreates_cache(tmp_path, index):
    assert index.avg_doc_length > 0  # fills the cached_property
    index.matching_ids("python")
    again = pickle.loads(pickle.dumps(index))
    assert again == index
    assert again.matching_ids.cache_info().currsize == 0


def test_open_index_closes_even_on_error(tmp_path):
    idx = build_index(docs(), "array", positions=True)
    save(idx, tmp_path / "i.bin")
    with pytest.raises(RuntimeError):
        with open_index(tmp_path / "i.bin") as opened:
            assert isinstance(opened, Index)
            raise RuntimeError("boom")
    assert opened._closed
    with pytest.raises(ValueError):
        opened["python"]


def test_posting_still_a_lab02_dataclass():
    assert {Posting(1, 2)} == {Posting(1, 2)}
