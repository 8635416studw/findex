"""Shared fixtures: a tiny newsgroup-like corpus, built once per test session.

Session scope = built once and shared by every test. That is fast, but it
means no test may change these objects (for example close the index): the
next test would then get a broken index. Tests that need to mutate something
build their own copy with tmp_path.
"""

from pathlib import Path

import pytest

from findex.corpus import iter_documents
from findex.index import Index, build_index
from findex.store import save

CORPUS: dict[str, str] = {
    "sci.space/1.txt": (
        "Subject: Shuttle launch\n\n"
        "The space shuttle launch was delayed. NASA said the shuttle is fine."
    ),
    "sci.space/2.txt": (
        "Subject: Moon base\n\nNASA plans a moon base. No shuttle this time."
    ),
    "sci.space/3.txt": "Subject: Orbit\n\nSpace is big. Orbit space station.",
    "rec.autos/4.txt": (
        "Subject: Engine oil\n\nChange the engine oil of your car every year."
    ),
    "rec.autos/5.txt": "Subject: Tires\n\nWinter tires for the car. Київ roads.",
    "sci.crypt/6.txt": (
        "Subject: Clipper chip\n\nThe clipper chip uses an encryption key."
    ),
}


@pytest.fixture(scope="session")
def corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("corpus") / "data" / "20news" / "train"
    for name, text in CORPUS.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


@pytest.fixture(scope="session")
def small_index(corpus_dir: Path) -> Index:
    """Built once. Do not close or modify it in a test."""
    return build_index(iter_documents(corpus_dir), "array", positions=True)


@pytest.fixture(scope="session")
def index_file(small_index: Index, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("index") / "index.bin"
    save(small_index, path)
    return path
