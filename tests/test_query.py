from pathlib import Path

import pytest

from findex.corpus import Document
from findex.index import build_index
from findex.query import And, Not, Or, Phrase, QuerySyntaxError, Term, parse


def test_or_has_lowest_precedence():
    assert parse("a OR b c") == Or(Term("a"), And(Term("b"), Term("c")))


def test_explicit_and_equals_implicit():
    assert parse("a AND b") == parse("a b") == And(Term("a"), Term("b"))


def test_not_binds_tightest():
    assert parse("a NOT b c") == And(And(Term("a"), Not(Term("b"))), Term("c"))


def test_parentheses_and_phrase():
    assert parse('python AND (async OR await) NOT java "event loop"') == And(
        And(
            And(Term("python"), Or(Term("async"), Term("await"))),
            Not(Term("java")),
        ),
        Phrase(("event", "loop")),
    )


def test_operators_build_the_same_trees():
    a, b, c = Term("a"), Term("b"), Term("c")
    assert (a | b & c) == parse("a OR b c")
    assert ~a == Not(a)


def test_words_are_normalised_like_documents():
    assert parse("NASA") == Term("nasa")
    assert parse('"Space Shuttle"') == Phrase(("space", "shuttle"))
    assert parse('"single"') == Term("single")


@pytest.mark.parametrize("bad", ["", "a OR", "(a b", "a b)", "NOT", "!!!"])
def test_syntax_errors(bad):
    with pytest.raises(QuerySyntaxError):
        parse(bad)


DOCS = [
    "python async event loop",  # 0
    "python await loop event",  # 1: words present, not as a phrase
    "java python event loop",  # 2
    "rust event loop",  # 3
]


@pytest.fixture
def index():
    return build_index(
        (Document(str(i), Path(f"{i}.txt"), t) for i, t in enumerate(DOCS)),
        "array",
        positions=True,
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("python", [0, 1, 2]),
        ('"event loop"', [0, 2, 3]),
        ('python AND (async OR await) NOT java "event loop"', [0]),
        ("python NOT java", [0, 1]),
        ("NOT python", [3]),
        ("rust OR java", [2, 3]),
        ("(rust OR java) loop", [2, 3]),
    ],
)
def test_evaluate(index, query, expected):
    assert list(parse(query).evaluate(index)) == expected


def test_phrase_needs_positions():
    idx = build_index([Document("0", Path("0.txt"), "a b")])
    with pytest.raises(ValueError):
        parse('"a b"').evaluate(idx)


def test_positive_terms_skip_not():
    assert parse('a (b OR c) NOT d "e f"').positive_terms() == ["a", "b", "c", "e", "f"]
