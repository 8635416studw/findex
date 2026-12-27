"""Lab 08: keyword, semantic and hybrid search over HTTP and on the pages."""

import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from findex.index import Index
from findex.semantic.model import MODEL_ROOT
from findex.semantic.modes import Semantic
from findex.semantic.vectors import save_vectors
from findex.store import save
from findex.web import create_app, main, service
from findex.web.settings import get_settings


@pytest.fixture
def both(web_app: Any, semantic: Semantic) -> TestClient:
    """The app of conftest.py, but with vectors."""
    web_app.state.semantic = semantic
    return TestClient(web_app)


# ---------------- the API ----------------


def test_keyword_is_the_default_and_looks_as_before(both: TestClient) -> None:
    plain = both.get("/search", params={"q": "shuttle"}).json()
    named = both.get("/search", params={"q": "shuttle", "mode": "keyword"}).json()
    assert plain["mode"] == "keyword"
    assert plain["results"] == named["results"]
    assert set(plain["results"][0]) == {"doc_id", "title", "score", "snippet"}


def test_semantic_mode_finds_other_words(both: TestClient) -> None:
    assert both.get("/search", params={"q": "vehicle"}).json()["total"] == 0
    body = both.get("/search", params={"q": "vehicle", "mode": "semantic"}).json()
    assert body["mode"] == "semantic"
    assert {r["title"] for r in body["results"][:2]} == {"Engine oil", "Tires"}
    assert 0 < body["results"][0]["score"] <= 1.0001
    assert "**" not in body["results"][0]["snippet"]  # no word to mark


def test_hybrid_mode_tells_both_places(both: TestClient) -> None:
    body = both.get("/search", params={"q": "shuttle", "mode": "hybrid"}).json()
    first = body["results"][0]
    assert (first["keyword_rank"], first["semantic_rank"]) == (1, 1)
    assert first["title"] == "Shuttle launch"
    assert any("keyword_rank" not in r for r in body["results"])


def test_a_question_does_not_have_to_be_a_valid_query(both: TestClient) -> None:
    question = {"q": "(my vehicle does not start"}
    assert both.get("/search", params=question).status_code == 422
    answer = both.get("/search", params={**question, "mode": "semantic"})
    assert answer.status_code == 200
    nothing = both.get("/search", params={"q": "NOT car", "mode": "semantic"})
    assert nothing.status_code == 422
    assert "not after NOT" in nothing.json()["detail"]


def test_unknown_mode_is_422(both: TestClient) -> None:
    response = both.get("/search", params={"q": "car", "mode": "telepathy"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["query", "mode"]


def test_stats_count_the_chunks(both: TestClient) -> None:
    assert both.get("/stats").json()["chunks"] == 6


def test_without_vectors_only_words_work(client: TestClient) -> None:
    assert client.get("/stats").json()["chunks"] == 0
    response = client.get("/search", params={"q": "car", "mode": "semantic"})
    assert response.status_code == 503
    assert "mode=keyword" in response.json()["detail"]
    page = client.get("/", params={"q": "car", "mode": "hybrid"})
    assert page.status_code == 503
    assert "only search by words" in page.text
    assert 'name="mode"' not in client.get("/").text  # nothing to choose
    assert "by meaning" not in client.get("/", params={"q": "vehicle"}).text


# ---------------- the pages ----------------


def test_the_toggle_keeps_the_chosen_mode(both: TestClient) -> None:
    start = both.get("/").text
    assert 'value="keyword" checked' in start
    assert "mode=semantic" in start  # one of the examples
    html = both.get("/", params={"q": "vehicle", "mode": "semantic"}).text
    assert 'value="semantic" checked' in html
    assert "Closest in meaning to “vehicle”" in html
    assert "Similarity" in html
    assert re.search(r'href="/doc/\d+\?q=vehicle&amp;mode=semantic&amp;passage=', html)
    assert "mode=semantic" in html.split("These results as JSON")[0].split("<a")[-1]


def test_no_match_offers_the_other_way(both: TestClient) -> None:
    html = both.get("/", params={"q": "vehicle"}).text
    assert "Nothing matches vehicle" in html
    assert 'href="/?q=vehicle&amp;mode=semantic">Search for the same thing' in html


def test_hybrid_page_shows_both_places(both: TestClient) -> None:
    html = both.get("/", params={"q": "shuttle", "mode": "hybrid"}).text
    assert "Places" in html
    assert "1 by words" in html
    assert "1 by meaning" in html
    assert "<mark>shuttle</mark>" in html


def test_document_page_marks_the_closest_passage(both: TestClient) -> None:
    hit = both.get("/search?q=vehicle&mode=semantic").json()["results"][0]
    text = both.get(f"/docs/{hit['doc_id']}").json()["text"]
    start = text.index("\n\n") + 2
    params = {"q": "vehicle", "mode": "semantic", "passage": f"{start}-{start + 5}"}
    html = both.get(f"/doc/{hit['doc_id']}", params=params).text
    assert '<div id="passage" class="near">' in html
    assert "is marked in the margin" in html
    assert "/?q=vehicle&amp;mode=semantic" in html  # back to the same results
    plain = both.get(f"/doc/{hit['doc_id']}?q=car").text
    assert 'id="passage"' not in plain
    assert "<mark>car</mark>" in plain
    assert both.get(f"/doc/{hit['doc_id']}?passage=x").status_code == 422


def test_passage_snippet_skips_what_others_wrote() -> None:
    text = "In article <1@x> ann@x writes:\n> old words\n\nMy own\nwords here.\n--\nBob"
    snippet = service.passage_snippet(text, (0, len(text)))
    assert snippet == [("My own words here.", False)]
    only_quotes = "> one\n> two"
    assert service.passage_snippet(only_quotes, (0, 11)) == [("> one > two", False)]


def test_passage_snippet_starts_with_a_whole_sentence() -> None:
    text = "A long story, and the end of it. Then the bike was gone. Nobody saw it."
    middle = (text.index("the end"), len(text))
    snippet = service.passage_snippet(text, middle)
    assert snippet == [("Then the bike was gone. Nobody saw it.", False)]


def test_body_lines_mark_the_lines_of_a_passage() -> None:
    body = "one\ntwo\nthree\nfour"
    lines = service.body_lines(body, [], (5, 9))
    assert [line.near for line in lines] == [False, True, True, False]
    assert not any(line.near for line in service.body_lines(body, []))


# ---------------- start-up ----------------


def test_vectors_next_to_the_index_are_loaded(
    small_index: Index,
    semantic: Semantic,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index_path = tmp_path / "index.bin"
    save(small_index, index_path)
    save_vectors(semantic.vectors, small_index, index_path)
    asked: list[Path] = []

    def fake_load(index: Index, path: Path, root: Path) -> Semantic:
        asked.extend([path, root])
        return semantic

    monkeypatch.setattr(main, "load_semantic", fake_load)
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.setenv("INDEX_PATH", str(index_path))
    monkeypatch.delenv("MODEL_ROOT", raising=False)
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:  # `with` runs the lifespan
            answer = client.get("/search?q=vehicle&mode=semantic")
            assert answer.json()["results"]
    finally:
        get_settings.cache_clear()
    assert asked == [index_path, MODEL_ROOT]
