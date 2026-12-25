"""A bigger end-to-end check. Takes a few seconds: marked slow.

uv run pytest -m "not slow"    # quick run while developing
"""

import random
from pathlib import Path

import pytest

from findex.corpus import iter_documents
from findex.index import build_index
from findex.store import load, save


@pytest.mark.slow
def test_three_thousand_documents_all_representations_agree(tmp_path: Path) -> None:
    rng = random.Random(42)
    vocabulary = [f"w{i}" for i in range(2000)]
    for i in range(3000):
        words = rng.choices(vocabulary, k=rng.randint(20, 200))
        (tmp_path / f"{i}.txt").write_text(" ".join(words), encoding="utf-8")

    slots = build_index(iter_documents(tmp_path), "slots")
    array = build_index(iter_documents(tmp_path), "array", positions=True)
    assert slots.num_docs == array.num_docs == 3000
    assert slots == array

    save(array, tmp_path / "index.bin")
    loaded = load(tmp_path / "index.bin")
    assert loaded == array
    some = vocabulary[:50]
    assert all(loaded[t] == array[t] for t in some if t in array)
