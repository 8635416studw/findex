"""Lab 07: the HTML pages and `findex serve`."""

import re
from pathlib import Path
from typing import Any

import pytest
import typer
from fastapi.testclient import TestClient

from findex import cli
from findex.corpus import iter_documents
from findex.index import build_index
from findex.web import create_app, pages, service
from findex.web.deps import get_index
from findex.web.settings import Settings, get_settings

# ---------------- start page and results ----------------


def test_start_page_has_the_form_and_examples(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'name="q"' in response.text
    assert "Search 6 test posts" in response.text
    assert "/?q=%22stanley+cup%22" in response.text


def test_results_are_highlighted_and_linked(client: TestClient) -> None:
    html = client.get("/", params={"q": "shuttle"}).text
    assert "2 matches" in html
    assert "<mark>shuttle</mark>" in html
    assert "Shuttle launch" in html
    assert "sci.space" in html
    assert re.search(r'href="/doc/\d+\?q=shuttle"', html)
    assert re.search(r'class="score">\d+\.\d\d<', html)
    assert 'value="shuttle"' in html  # the form keeps the query


def test_empty_result_says_what_to_do(client: TestClient) -> None:
    response = client.get("/", params={"q": "zebra"})
    assert response.status_code == 200
    assert "Nothing matches zebra" in response.text


def test_bad_query_is_explained_on_the_page(client: TestClient) -> None:
    response = client.get("/", params={"q": "shuttle OR"})
    assert response.status_code == 422
    assert "This query cannot be read" in response.text


@pytest.fixture
def many(tmp_path: Path) -> TestClient:
    """25 posts that all match "apple", one of them with HTML inside."""
    root = tmp_path / "rec.food.cooking"
    root.mkdir()
    for i in range(25):
        text = f"From: cook{i}@example.com\nSubject: Pie {i}\n\nAn apple a day.\n"
        if i == 7:
            text += "> quoted apple\n<script>alert('apple')</script>\n"
        (root / f"{i:02}.txt").write_text(text, encoding="utf-8")
    index = build_index(iter_documents(tmp_path), "array", positions=True)
    app = create_app()
    app.dependency_overrides[get_index] = lambda: index
    app.dependency_overrides[get_settings] = lambda: Settings(
        index_path=Path("not-used.bin"), _env_file=None
    )
    return TestClient(app)


def test_pagination_links(many: TestClient) -> None:
    first = many.get("/", params={"q": "apple"}).text
    assert 'rel="next" href="/?q=apple&amp;page=2"' in first
    assert 'rel="prev"' not in first
    last = many.get("/", params={"q": "apple", "page": 3, "scorer": "tfidf"}).text
    assert 'rel="prev" href="/?q=apple&amp;scorer=tfidf&amp;page=2"' in last
    assert 'rel="next"' not in last
    assert last.count('class="rank"') == 5
    assert '<ol class="bands results" start="21">' in last
    assert "There is no page 4" in many.get("/", params={"q": "apple", "page": 4}).text


def test_page_numbers_leave_gaps() -> None:
    assert pages.page_numbers(1, 1) == [1]
    assert pages.page_numbers(2, 4) == [1, 2, 3, 4]
    assert pages.page_numbers(6, 42) == [1, None, 4, 5, 6, 7, 8, None, 42]
    assert pages.page_numbers(42, 42) == [1, None, 40, 41, 42]


# ---------------- the document page ----------------


def test_document_page(many: TestClient) -> None:
    hits = many.get("/search", params={"q": "pie", "k": 100}).json()["results"]
    doc_id = next(h["doc_id"] for h in hits if h["title"] == "Pie 7")
    html = many.get(f"/doc/{doc_id}", params={"q": "apple"}).text
    assert "<h1>Pie 7</h1>" in html
    assert "cook7@example.com" in html
    assert "rec.food.cooking" in html
    assert "An <mark>apple</mark> a day." in html
    assert '<div class="quoted">&gt; quoted <mark>apple</mark></div>' in html
    # a post is text: its HTML must never become part of the page
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_document_page_with_a_broken_query_is_just_unmarked(many: TestClient) -> None:
    response = many.get("/doc/1", params={"q": "apple OR"})
    assert response.status_code == 200
    assert "An apple a day." in response.text


@pytest.mark.parametrize(
    ("path", "status"),
    [("/doc/999", 404), ("/no/such/page", 404), ("/?q=nasa&page=0", 422)],
)
def test_errors_in_the_browser_are_pages(
    client: TestClient, path: str, status: int
) -> None:
    response = client.get(path)
    assert response.status_code == status
    assert response.headers["content-type"].startswith("text/html")
    assert "Start a new search" in response.text


def test_a_crash_on_a_page_shows_the_request_id(web_app: Any) -> None:
    def broken() -> None:
        raise RuntimeError("secret detail")

    web_app.dependency_overrides[get_index] = broken
    response = TestClient(web_app).get("/", headers={"X-Request-ID": "crash-2"})
    assert response.status_code == 500
    assert "crash-2" in response.text
    assert "secret detail" not in response.text


def test_static_files(client: TestClient) -> None:
    assert "text/css" in client.get("/static/style.css").headers["content-type"]
    assert client.get("/static/icon.svg").status_code == 200


# ---------------- preparing a post for reading ----------------


def test_split_post_separates_the_header() -> None:
    text = (
        "From: a@b.c (Ann)\nSubject: Hi\nOrganization: Home,\n  sweet home\n"
        "Lines: 1\n\n\nHello: there\n"
    )
    headers, body = service.split_post(text)
    assert headers == [("From", "a@b.c (Ann)"), ("Organization", "Home,")]
    assert body == "Hello: there"


@pytest.mark.parametrize(
    "text", ["Just text.\n\nMore.", "", "Note: x\nplain line\n\ny"]
)
def test_split_post_leaves_other_texts_alone(text: str) -> None:
    assert service.split_post(text) == ([], text)


def test_snippet_prefers_the_body_to_the_header() -> None:
    text = "From: a@b.c\nSubject: Oil change\n\nThe oil was black.\n"
    assert service.best_snippet(text, ["oil"]) == [
        ("The ", False),
        ("oil", True),
        (" was black.", False),
    ]
    only_in_the_header = service.best_snippet(text, ["change"])
    assert ("change", True) in only_in_the_header


def test_body_lines_keep_every_character() -> None:
    body = "One apple\n\n  > two\nthree\tapple"
    lines = service.body_lines(body, ["apple"])
    assert "\n".join("".join(p for p, _ in ln.parts) for ln in lines) == body
    assert [ln.quoted for ln in lines] == [False, False, True, False]
    assert lines[3].parts == [("three\t", False), ("apple", True)]


@pytest.mark.parametrize(
    ("path", "group"),
    [
        ("data/20news/train/sci.space/60804.txt", "sci.space"),
        ("data\\20news\\train\\rec.autos\\1.txt", "rec.autos"),
        ("data/crawl.jsonl#12", ""),
        ("notes.txt", ""),
    ],
)
def test_group_of(path: str, group: str) -> None:
    assert service.group_of(path) == group


# ---------------- findex serve ----------------


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """`findex serve` with uvicorn.run replaced: records how it was called."""
    calls: dict[str, Any] = {}

    def fake_run(app: str, **options: Any) -> None:
        calls.update(options, app=app)

    monkeypatch.setattr("uvicorn.run", fake_run)
    monkeypatch.chdir(tmp_path)  # no .env here
    for name in ("INDEX_PATH", "PORT", "LOG_LEVEL"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    return calls


def test_serve_passes_its_options_to_uvicorn(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    index_file = tmp_path / "index.bin"
    index_file.touch()
    monkeypatch.setenv("INDEX_PATH", str(index_file))
    monkeypatch.setenv("PORT", "10000")
    cli.serve_command(workers=4)
    assert served["app"] == "findex.web:app"
    assert (served["port"], served["workers"]) == (10000, 4)
    assert served["host"] == "127.0.0.1"
    cli.serve_command(port=8123, host="0.0.0.0")
    assert (served["port"], served["workers"], served["host"]) == (8123, 1, "0.0.0.0")


def test_serve_without_an_index_is_one_clear_line(
    served: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(typer.Exit) as missing:
        cli.serve_command()
    assert missing.value.exit_code == 1
    assert "INDEX_PATH: Field required" in capsys.readouterr().err

    monkeypatch.setenv("INDEX_PATH", "no-such-file.bin")
    with pytest.raises(typer.Exit):
        cli.serve_command()
    assert "index file not found: no-such-file.bin" in capsys.readouterr().err
    assert served == {}  # the server was never started
