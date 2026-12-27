"""Lab 07: the JSON API, through TestClient, with a tiny index injected.

No test here reads an index file: `client` (conftest.py) replaces get_index
with app.dependency_overrides, and the start-up tests replace load().
"""

import inspect
import json
import logging
from pathlib import Path
from typing import Any

import anyio.to_thread
import pytest
from fastapi.testclient import TestClient

from findex.corpus import iter_documents
from findex.index import Index, build_index
from findex.web import api, create_app, main
from findex.web.deps import get_index
from findex.web.logs import JsonFormatter, request_id_var
from findex.web.settings import Settings, get_settings

# ---------------- GET /search ----------------


def test_search_returns_ranked_results(client: TestClient) -> None:
    response = client.get("/search", params={"q": "shuttle"})
    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "shuttle"
    assert body["total"] == 2
    assert body["took_ms"] >= 0
    assert [set(r) for r in body["results"]] == [
        {"doc_id", "title", "score", "snippet"}
    ] * 2
    assert body["results"][0]["title"] == "Shuttle launch"
    assert "**shuttle**" in body["results"][0]["snippet"]
    scores = [r["score"] for r in body["results"]]
    assert scores == sorted(scores, reverse=True)


def test_pages_cover_every_match_exactly_once(client: TestClient) -> None:
    whole = client.get("/search", params={"q": "space OR nasa OR car"}).json()
    assert whole["total"] == len(whole["results"]) == 5
    paged: list[dict[str, Any]] = []
    for page in (1, 2, 3):
        body = client.get(
            "/search", params={"q": "space OR nasa OR car", "k": 2, "page": page}
        ).json()
        assert (body["total"], body["pages"], body["page"]) == (5, 3, page)
        paged += body["results"]
    assert paged == whole["results"]


def test_page_after_the_last_one_is_empty_not_an_error(client: TestClient) -> None:
    response = client.get("/search", params={"q": "shuttle", "page": 9})
    assert response.status_code == 200
    assert response.json()["results"] == []
    assert response.json()["total"] == 2


def test_no_match(client: TestClient) -> None:
    body = client.get("/search", params={"q": "zebra"}).json()
    assert (body["total"], body["pages"], body["results"]) == (0, 0, [])


def test_scorer_changes_the_scores(client: TestClient) -> None:
    bm25 = client.get("/search", params={"q": "shuttle"}).json()
    tfidf = client.get("/search", params={"q": "shuttle", "scorer": "tfidf"}).json()
    assert tfidf["scorer"] == "tfidf"
    assert bm25["results"][0]["score"] != tfidf["results"][0]["score"]


def test_the_query_language_works_over_http(client: TestClient) -> None:
    query = '"space shuttle" (nasa OR esa) NOT moon'
    body = client.get("/search", params={"q": query}).json()
    assert [r["title"] for r in body["results"]] == ["Shuttle launch"]


@pytest.mark.parametrize(
    ("params", "field"),
    [
        ({}, "q"),
        ({"q": ""}, "q"),
        ({"q": "x" * 201}, "q"),
        ({"q": "nasa", "k": "abc"}, "k"),
        ({"q": "nasa", "k": 0}, "k"),
        ({"q": "nasa", "k": 101}, "k"),
        ({"q": "nasa", "scorer": "bm42"}, "scorer"),
        ({"q": "nasa", "page": 0}, "page"),
    ],
)
def test_invalid_parameters_are_422(
    client: TestClient, params: dict[str, Any], field: str
) -> None:
    response = client.get("/search", params=params)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["query", field]


@pytest.mark.parametrize("query", ["shuttle OR", "(nasa", "   ", "---"])
def test_a_query_that_cannot_be_parsed_is_422(client: TestClient, query: str) -> None:
    response = client.get("/search", params={"q": query})
    assert response.status_code == 422
    assert response.json()["detail"].startswith("bad query: ")


def test_phrase_without_positions_is_422(corpus_dir: Path) -> None:
    index = build_index(iter_documents(corpus_dir), "array", positions=False)
    app = create_app()
    app.dependency_overrides[get_index] = lambda: index
    response = TestClient(app).get("/search", params={"q": '"space shuttle"'})
    assert response.status_code == 422
    assert "positions" in response.json()["detail"]


def test_search_is_a_plain_def() -> None:
    """The lab 07 decision: CPU work stays off the event loop (docs/lab-reports.md)."""
    assert not inspect.iscoroutinefunction(api.search)


# ---------------- GET /docs/{doc_id}, /stats, /health ----------------


def test_document(client: TestClient) -> None:
    hit = client.get("/search", params={"q": "clipper"}).json()["results"][0]
    body = client.get(f"/docs/{hit['doc_id']}").json()
    assert body["title"] == "Clipper chip"
    assert "encryption key" in body["text"]
    assert body["source"].endswith("sci.crypt/6.txt")


def test_unknown_document_is_404(client: TestClient) -> None:
    response = client.get("/docs/999")
    assert response.status_code == 404
    assert response.json() == {"detail": "no document with id 999"}


@pytest.mark.parametrize("doc_id", ["abc", "-1"])
def test_document_id_must_be_a_number(client: TestClient, doc_id: str) -> None:
    assert client.get(f"/docs/{doc_id}").status_code == 422


def test_docs_page_and_schema_still_work(client: TestClient) -> None:
    """GET /docs is FastAPI's own page; /docs/{doc_id} must not hide it."""
    page = client.get("/docs")
    assert page.status_code == 200
    assert "Swagger UI" in page.text
    schema = client.get("/openapi.json").json()
    assert {"/search", "/docs/{doc_id}", "/stats", "/health"} == set(schema["paths"])
    parameters = schema["paths"]["/search"]["get"]["parameters"]
    k = next(p for p in parameters if p["name"] == "k")
    assert (k["schema"]["minimum"], k["schema"]["maximum"]) == (1, 100)


def test_stats(client: TestClient, small_index: Index) -> None:
    body = client.get("/stats").json()
    assert body["documents"] == small_index.num_docs
    assert body["vocabulary"] == len(small_index)
    assert body["positions"] is True
    assert body["index_size_bytes"] is None  # the injected index has no file
    assert body["uptime_s"] >= 0


def test_health_is_ok_with_an_index(client: TestClient) -> None:
    response = client.get("/health")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})


@pytest.mark.parametrize("path", ["/health", "/search?q=nasa", "/docs/1"])
def test_503_while_no_index_is_loaded(path: str) -> None:
    client = TestClient(create_app())  # no override, and the lifespan did not run
    response = client.get(path)
    assert response.status_code == 503
    assert response.json() == {"detail": "the index is not loaded"}


# ---------------- request ids and crashes ----------------


def test_every_answer_has_a_request_id(client: TestClient) -> None:
    first = client.get("/health").headers["x-request-id"]
    second = client.get("/health").headers["x-request-id"]
    assert first and second and first != second


def test_request_id_from_a_proxy_is_kept_if_it_is_safe(client: TestClient) -> None:
    kept = client.get("/health", headers={"X-Request-ID": "proxy-42"})
    assert kept.headers["x-request-id"] == "proxy-42"
    dirty = client.get("/health", headers={"X-Request-ID": 'a" b {}'})
    assert dirty.headers["x-request-id"] != 'a" b {}'


def test_a_crash_is_logged_with_its_id_and_answered_without_a_traceback(
    web_app: Any, caplog: pytest.LogCaptureFixture
) -> None:
    def broken() -> Index:
        raise RuntimeError("secret detail")

    web_app.dependency_overrides[get_index] = broken
    with caplog.at_level(logging.INFO, logger="findex.web"):
        response = TestClient(web_app).get(
            "/search?q=nasa", headers={"X-Request-ID": "crash-1"}
        )
    assert response.status_code == 500
    assert response.json() == {
        "detail": "Internal Server Error",
        "request_id": "crash-1",
    }
    assert "secret detail" not in response.text
    record = next(r for r in caplog.records if r.levelno == logging.ERROR)
    assert record.exc_info is not None
    assert "secret detail" in str(record.exc_info[1])


def test_log_lines_are_json_with_the_request_id() -> None:
    record = logging.LogRecord("x", logging.INFO, "f.py", 1, "hi %s", ("там",), None)
    record.fields = {"status": 200}
    token = request_id_var.set("abc")
    try:
        entry = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)
    assert entry["message"] == "hi там"
    assert (entry["request_id"], entry["status"]) == ("abc", 200)


# ---------------- start-up: settings and lifespan ----------------


@pytest.fixture
def clean_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """No settings from this machine: empty folder (no .env), empty variables."""
    monkeypatch.chdir(tmp_path)
    for name in ("INDEX_PATH", "PORT", "LOG_LEVEL", "CORPUS_NAME", "THREADS"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


def test_settings_come_from_the_environment(clean_settings: Any) -> None:
    clean_settings.setenv("INDEX_PATH", "/srv/index.bin")
    clean_settings.setenv("PORT", "10000")
    clean_settings.setenv("LOG_LEVEL", "debug")
    settings = get_settings()
    assert settings.index_path == Path("/srv/index.bin")
    assert (settings.port, settings.log_level) == (10000, "DEBUG")


def test_settings_from_a_dotenv_file(clean_settings: Any, tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("INDEX_PATH=a.bin\nPORT=9000\n", encoding="utf-8")
    assert get_settings().port == 9000
    get_settings.cache_clear()
    clean_settings.setenv("PORT", "9001")  # a real variable wins over the file
    assert get_settings().port == 9001


@pytest.mark.parametrize(
    "values", [{}, {"INDEX_PATH": "a.bin", "PORT": "99999"}], ids=["none", "port"]
)
def test_bad_settings_are_refused(clean_settings: Any, values: dict[str, str]) -> None:
    for name, value in values.items():
        clean_settings.setenv(name, value)
    with pytest.raises(ValueError):  # pydantic's ValidationError is one
        get_settings()


def test_lifespan_loads_once_and_closes(clean_settings: Any, corpus_dir: Path) -> None:
    index = build_index(iter_documents(corpus_dir), "array", positions=True)
    loaded: list[Path] = []

    def fake_load(path: Path, mmap: bool = False) -> Index:
        loaded.append(path)
        return index

    async def pool_size() -> float:
        return anyio.to_thread.current_default_thread_limiter().total_tokens

    clean_settings.setenv("INDEX_PATH", "some.bin")
    clean_settings.setenv("THREADS", "3")
    clean_settings.setattr(main, "load", fake_load)
    with TestClient(create_app()) as client:  # `with` runs the lifespan
        for _ in range(3):
            assert client.get("/search?q=shuttle").json()["total"] == 2
        assert client.portal is not None
        assert client.portal.call(pool_size) == 3
    assert loaded == [Path("some.bin")]
    with pytest.raises(ValueError, match="closed"):
        index["shuttle"]


def test_missing_index_stops_the_start(clean_settings: Any) -> None:
    clean_settings.setenv("INDEX_PATH", "no-such-file.bin")
    with pytest.raises(FileNotFoundError), TestClient(create_app()):
        pass


def test_settings_object_can_be_built_by_hand() -> None:
    settings = Settings(index_path=Path("x.bin"), _env_file=None)
    assert settings.index_path == Path("x.bin")
