import inspect

import pytest

from findex.tokenize import tokenize


def toks(text: str) -> list[str]:
    return list(tokenize(text))


def test_is_generator():
    assert inspect.isgenerator(tokenize("hello"))


def test_empty_string():
    assert toks("") == []


def test_mixed_case_is_casefolded():
    assert toks("Hello WORLD hElLo") == ["hello", "world", "hello"]


def test_casefold_not_lower():
    # lower() would give "straße"; casefold() gives "strasse"
    assert toks("Straße") == ["strasse"]


def test_cyrillic():
    assert toks("Привіт, Світе! Київ") == ["привіт", "світе", "київ"]


def test_combining_mark_is_normalized():
    composed = "caf\u00e9"  # é as one code point
    decomposed = "cafe\u0301"  # e + combining acute accent
    assert composed != decomposed
    assert toks(composed) == toks(decomposed) == ["café"]


def test_combining_stress_mark_stays_inside_word():
    # Cyrillic о + stress mark has no precomposed form; must not split the word
    assert toks("моло\u0301ко") == ["моло\u0301ко"]


def test_punctuation_is_dropped():
    assert toks("Hi!!! (yes), no... ok?") == ["hi", "yes", "no", "ok"]


def test_apostrophes():
    # all apostrophe styles become ', edge apostrophes are dropped
    assert toks("п’ять п'ять пʼять don't 'quoted'") == [
        "п'ять",
        "п'ять",
        "п'ять",
        "don't",
        "quoted",
    ]


def test_hyphens():
    assert toks("будь-який well-known - -- -edge-") == [
        "будь-який",
        "well-known",
        "edge",
    ]


def test_digits():
    assert toks("In 2024 covid19 cost 3.14") == [
        "in",
        "2024",
        "covid19",
        "cost",
        "3",
        "14",
    ]


def test_underscore_splits():
    assert toks("snake_case") == ["snake", "case"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello", ["hello"]),
        ("ПРИВІТ", ["привіт"]),
        ("Ґанок і їжак", ["ґанок", "і", "їжак"]),
        ("ΣΟΦΙΑ", ["σοφια"]),  # casefold maps final and normal sigma alike
        ("ﬁle", ["file"]),  # the "fi" ligature casefolds to two letters
        ("e\u0301te\u0301", ["été"]),  # combining accents composed by NFC
        ("日本語 text", ["日本語", "text"]),
        ("a.b,c;d", ["a", "b", "c", "d"]),
        ("", []),
    ],
)
def test_unicode_table(text, expected):
    assert toks(text) == expected
