from findex.snippets import make_snippet


def test_highlights_and_picks_best_window():
    text = "nasa " + "x " * 200 + "the space shuttle launched today " + "y " * 200
    s = make_snippet(text, ["space", "shuttle", "nasa"])
    assert "**space** **shuttle**" in s
    assert s.startswith("...") and s.endswith("...")
    assert len(s) < 250


def test_case_is_kept_in_the_original_text():
    assert "**NASA**" in make_snippet("Hello NASA world", ["nasa"])


def test_no_match_returns_the_beginning():
    assert make_snippet("just some text", ["zzz"]) == "just some text"
