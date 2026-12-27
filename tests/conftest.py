"""Shared fixtures: a tiny newsgroup-like corpus, built once per test session.

Session scope = built once and shared by every test. That is fast, but it
means no test may change these objects (for example close the index): the
next test would then get a broken index. Tests that need to mutate something
build their own copy with tmp_path.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from findex.corpus import iter_documents
from findex.index import Index, build_index
from findex.store import save

if TYPE_CHECKING:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from findex.semantic.modes import Semantic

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


# ---------------- lab 08: vectors from a fake model ----------------


@pytest.fixture(scope="session")
def semantic(small_index: Index) -> Semantic:
    """One chunk per document, embedded by a model that knows a few synonyms."""
    import numpy as np
    from fake_model import FakeEmbedder

    from findex.semantic.modes import Semantic
    from findex.semantic.vectors import Vectors
    from findex.snippets import read_document

    embedder = FakeEmbedder()
    texts = [read_document(meta.path) for meta in small_index.doc_meta.values()]
    matrix = np.array([embedder.embed_text(text) for text in texts])
    where = np.array([(d, 0, len(t)) for d, t in enumerate(texts)], dtype=np.int32)
    return Semantic(Vectors(matrix, where, "fake"), embedder)


# ---------------- lab 07: the web app ----------------


@pytest.fixture
def web_app(small_index: Index) -> FastAPI:
    """The real app with the tiny index injected instead of an index file.

    TestClient(app) without a `with` block does not run the lifespan, so
    nothing is loaded from disk and INDEX_PATH does not have to exist.
    """
    from findex.web import create_app
    from findex.web.deps import get_index
    from findex.web.settings import Settings, get_settings

    settings = Settings(
        index_path=Path("not-used.bin"), corpus_name="test posts", _env_file=None
    )
    app = create_app()
    app.dependency_overrides[get_index] = lambda: small_index
    app.dependency_overrides[get_settings] = lambda: settings
    return app


@pytest.fixture
def client(web_app: FastAPI) -> TestClient:
    from fastapi.testclient import TestClient

    return TestClient(web_app)
