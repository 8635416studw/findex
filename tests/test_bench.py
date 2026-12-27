"""Lab 08: benchmarks. CI runs them twice, with the code of the previous commit
and with this one, and fails if one got more than 1.5 times slower.

    uv run pytest tests/test_bench.py --benchmark-enable

In a normal test run nothing is measured: every function is just called once
(--benchmark-disable in pyproject.toml). Only names that lab 07 already had are
used here, so that an older commit can run this file too.
"""

import random
from pathlib import Path
from typing import Any

import pytest

from findex.corpus import iter_documents
from findex.index import Index, build_index
from findex.rank import search
from findex.store import load, save


@pytest.fixture(scope="module")
def posts(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """1,500 posts of random words. Like in a language, few words are very common:
    word number n is n times rarer than the first one (Zipf's law)."""
    rng = random.Random(8)
    words = [f"w{n}" for n in range(1, 5001)]
    weights = [1 / n for n in range(1, 5001)]
    root = tmp_path_factory.mktemp("bench")
    for number in range(1500):
        text = " ".join(rng.choices(words, weights, k=rng.randint(20, 300)))
        (root / f"{number:04}.txt").write_text(text, encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def index_path(posts: Path) -> Path:
    path = posts / "index.bin"
    save(build_index(iter_documents(posts), "array", positions=True), path)
    return path


@pytest.fixture(scope="module")
def index(index_path: Path) -> Index:
    return load(index_path)


@pytest.mark.parametrize(
    "query",
    ["w1 OR w2 OR w3", "w1 w2 w30 NOT w4", '"w1 w2"'],
    ids=["common words", "all of them", "phrase"],
)
def test_bench_search(benchmark: Any, index: Index, query: str) -> None:
    cached = getattr(index, "matching", index.matching_ids)

    def run() -> int:
        cached.cache_clear()  # measure the search, not the cache
        return len(search(index, query))

    assert benchmark(run) == 10


def test_bench_build_index(benchmark: Any, posts: Path) -> None:
    documents = list(iter_documents(posts))[:300]
    built = benchmark(lambda: build_index(documents, "array", positions=True))
    assert built.num_docs == 300


def test_bench_load(benchmark: Any, index_path: Path) -> None:
    assert benchmark(load, index_path).num_docs == 1500
