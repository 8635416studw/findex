import random
from pathlib import Path

import pytest

from findex.corpus import Document
from findex.index import build_index
from findex.search import (
    difference,
    evaluate,
    intersect,
    parse,
    set_difference,
    set_intersect,
    set_union,
    union,
)

DOCS = [
    "space shuttle nasa",
    "car engine",
    "space car",
    "shuttle bus",
    "nasa space station",
]


@pytest.fixture
def index():
    return build_index(
        Document(str(i), Path(f"{i}.txt"), t) for i, t in enumerate(DOCS)
    )


def test_merges_match_sets_on_random_lists():
    rng = random.Random(0)
    for _ in range(200):
        a = sorted(rng.sample(range(50), rng.randint(0, 20)))
        b = sorted(rng.sample(range(50), rng.randint(0, 20)))
        assert intersect(a, b) == set_intersect(a, b)
        assert union(a, b) == set_union(a, b)
        assert difference(a, b) == set_difference(a, b)


def test_parse():
    assert parse("a b OR c NOT d") == [
        ("AND", "a"),
        ("AND", "b"),
        ("OR", "c"),
        ("NOT", "d"),
    ]


@pytest.mark.parametrize("engine", ["merge", "set"])
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("space", [0, 2, 4]),
        ("space nasa", [0, 4]),
        ("SPACE Nasa", [0, 4]),  # same normalization as the documents
        ("car OR bus", [1, 2, 3]),
        ("space NOT nasa", [2]),
        ("NOT space", [1, 3]),
        ("space OR car NOT engine", [0, 2, 4]),  # left to right
        ("unknown", []),
        ("", []),
    ],
)
def test_queries(index, engine, query, expected):
    assert evaluate(index, query, engine) == expected


def test_skewed_intersect_uses_bisect_path_correctly():
    rng = random.Random(1)
    for _ in range(50):
        big = sorted(rng.sample(range(10_000), 3_000))
        small = sorted(rng.sample(range(10_000), 20))
        assert intersect(small, big) == set_intersect(small, big)
        assert intersect(big, small) == set_intersect(small, big)
