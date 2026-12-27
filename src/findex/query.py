"""Lab 03, M3: the query language, parsed into a tree.

    python AND (async OR await) NOT java "event loop"

Grammar (recursive descent: one function per rule):

    or_expr  -> and_expr ('OR' and_expr)*
    and_expr -> not_expr ('AND'? not_expr)*      # a space means AND
    not_expr -> 'NOT' not_expr | atom
    atom     -> WORD | "quoted phrase" | '(' or_expr ')'

So NOT binds tightest, then AND, then OR:
    a OR b c      ==  Or(Term('a'), And(Term('b'), Term('c')))
    a b NOT c     ==  And(And(Term('a'), Term('b')), Not(Term('c')))

Operators must be UPPERCASE. Every word and phrase goes through the same
tokenize() as the documents (NFC + casefold), so "NASA" finds "nasa".
Nodes are frozen dataclasses: they compare by value (that is how the parser
tests compare whole trees) and can be combined with &, |, ~.

Every node can find its documents in two ways:

    evaluate(index)  sorted lists of doc_ids, merged in Python (labs 02 and 03)
    mask(index)      one True/False per document in a NumPy array (lab 08), so
                     AND, OR and NOT are &, | and ~ on whole arrays
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from findex.block import found_in
from findex.search import difference, intersect, union
from findex.tokenize import tokenize

if TYPE_CHECKING:
    from findex.index import Index


Mask = NDArray[np.bool_]


class QuerySyntaxError(ValueError):
    pass


class Node:
    """Base class: operator overloading shared by all nodes."""

    def __and__(self, other: Node) -> Node:
        return And(self, other)

    def __or__(self, other: Node) -> Node:
        return Or(self, other)

    def __invert__(self) -> Node:
        return Not(self)

    def evaluate(self, index: Index) -> Sequence[int]:
        """Sorted doc_ids that match this (sub)query."""
        raise NotImplementedError

    def mask(self, index: Index) -> Mask:
        """mask[d] is True if document d matches this (sub)query."""
        raise NotImplementedError

    def positive_terms(self) -> list[str]:
        """Terms that should add to the score (everything not under NOT)."""
        raise NotImplementedError


@dataclass(frozen=True)
class Term(Node):
    term: str

    def evaluate(self, index: Index) -> Sequence[int]:
        return index.doc_ids(self.term)

    def mask(self, index: Index) -> Mask:
        mask = np.zeros(index.num_docs, dtype=np.bool_)
        mask[index.arrays(self.term)[0]] = True
        return mask

    def positive_terms(self) -> list[str]:
        return [self.term]


@dataclass(frozen=True)
class Phrase(Node):
    terms: tuple[str, ...]

    def evaluate(self, index: Index) -> Sequence[int]:
        if not index.has_positions:
            raise ValueError("phrase queries need positions: rebuild with --positions")
        # 1) documents that contain every word of the phrase
        candidates: Sequence[int] = index.doc_ids(self.terms[0])
        for term in self.terms[1:]:
            candidates = intersect(candidates, index.doc_ids(term))
        if not candidates:
            return []
        wanted = set(candidates)
        # 2) positions of each word, only in those documents
        where = [
            {p.doc_id: p.positions for p in index[t] if p.doc_id in wanted}
            for t in self.terms
        ]
        sets = [{d: set(pos) for d, pos in w.items()} for w in where[1:]]
        # 3) word i must sit at position start + i
        out: list[int] = []
        for doc in candidates:
            for start in where[0][doc]:
                if all(start + i in s[doc] for i, s in enumerate(sets, start=1)):
                    out.append(doc)
                    break
        return out

    def mask(self, index: Index) -> Mask:
        if not index.has_positions:
            raise ValueError("phrase queries need positions: rebuild with --positions")
        # only documents that contain every word can contain the phrase
        candidates = Term(self.terms[0]).mask(index)
        for term in self.terms[1:]:
            candidates &= Term(term).mask(index)
        # a place in the corpus as ONE number: document * width + position. Word
        # i has to stand i places after word 0, so its places are moved back by i
        width = int(index.doc_len.max(initial=0)) + len(self.terms)
        starts = np.empty(0, dtype=np.int64)
        for i, term in enumerate(self.terms):
            ids, tfs, positions = index.arrays(term)
            document = np.repeat(ids, tfs)  # the document of every position
            keep = candidates[document]
            places = document[keep].astype(np.int64) * width + positions[keep] - i
            starts = places if i == 0 else starts[found_in(starts, places)]
        mask = np.zeros(index.num_docs, dtype=np.bool_)
        mask[starts // width] = True
        return mask

    def positive_terms(self) -> list[str]:
        return list(self.terms)


@dataclass(frozen=True)
class And(Node):
    left: Node
    right: Node

    def evaluate(self, index: Index) -> Sequence[int]:
        # "a NOT b" is evaluated as a difference, without building NOT b
        if isinstance(self.right, Not):
            return difference(
                self.left.evaluate(index), self.right.child.evaluate(index)
            )
        if isinstance(self.left, Not):
            return difference(
                self.right.evaluate(index), self.left.child.evaluate(index)
            )
        return intersect(self.left.evaluate(index), self.right.evaluate(index))

    def mask(self, index: Index) -> Mask:
        return self.left.mask(index) & self.right.mask(index)

    def positive_terms(self) -> list[str]:
        return self.left.positive_terms() + self.right.positive_terms()


@dataclass(frozen=True)
class Or(Node):
    left: Node
    right: Node

    def evaluate(self, index: Index) -> Sequence[int]:
        return union(self.left.evaluate(index), self.right.evaluate(index))

    def mask(self, index: Index) -> Mask:
        return self.left.mask(index) | self.right.mask(index)

    def positive_terms(self) -> list[str]:
        return self.left.positive_terms() + self.right.positive_terms()


@dataclass(frozen=True)
class Not(Node):
    child: Node

    def evaluate(self, index: Index) -> Sequence[int]:
        return difference(index.all_doc_ids(), self.child.evaluate(index))

    def mask(self, index: Index) -> Mask:
        return ~self.child.mask(index)

    def positive_terms(self) -> list[str]:
        return []


# ---------------- lexer ----------------

_TOKEN = re.compile(r'\s*(?:(\()|(\))|"([^"]*)"?|([^\s()"]+))')
KEYWORDS = ("AND", "OR", "NOT")


def lex(text: str) -> list[tuple[str, str]]:
    """'a ("c d")' -> [('WORD','a'), ('(','('), ('PHRASE','c d'), (')',')')]."""
    tokens: list[tuple[str, str]] = []
    pos = 0
    text = text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None or m.end() == pos:
            raise QuerySyntaxError(f"cannot read query at position {pos}")
        pos = m.end()
        lpar, rpar, phrase, word = m.groups()
        if lpar:
            tokens.append(("(", "("))
        elif rpar:
            tokens.append((")", ")"))
        elif phrase is not None:
            tokens.append(("PHRASE", phrase))
        elif word in KEYWORDS:
            tokens.append((word, word))
        elif word:
            tokens.append(("WORD", word))
    return tokens


# ---------------- parser ----------------


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> str | None:
        return self.tokens[self.i][0] if self.i < len(self.tokens) else None

    def take(self) -> tuple[str, str]:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def or_expr(self) -> Node:
        node = self.and_expr()
        while self.peek() == "OR":
            self.take()
            node = Or(node, self.and_expr())
        return node

    def and_expr(self) -> Node:
        node = self.not_expr()
        while self.peek() not in (None, "OR", ")"):
            if self.peek() == "AND":
                self.take()
            node = And(node, self.not_expr())
        return node

    def not_expr(self) -> Node:
        if self.peek() == "NOT":
            self.take()
            return Not(self.not_expr())
        return self.atom()

    def atom(self) -> Node:
        kind = self.peek()
        if kind is None:
            raise QuerySyntaxError("query ended too early (missing word?)")
        if kind == "(":
            self.take()
            node = self.or_expr()
            if self.peek() != ")":
                raise QuerySyntaxError("missing ')'")
            self.take()
            return node
        if kind in ("WORD", "PHRASE"):
            _, text = self.take()
            terms = list(tokenize(text))
            if not terms:
                raise QuerySyntaxError(f"{text!r} contains no searchable word")
            if kind == "PHRASE" and len(terms) > 1:
                return Phrase(tuple(terms))
            # a word like "snake_case" gives two tokens: both must be present
            node: Node = Term(terms[0])
            for t in terms[1:]:
                node = And(node, Term(t))
            return node
        raise QuerySyntaxError(f"unexpected {kind!r}")


def parse(text: str) -> Node:
    """Turn a query string into a tree of Term/Phrase/And/Or/Not nodes."""
    tokens = lex(text)
    if not tokens:
        raise QuerySyntaxError("empty query")
    parser = _Parser(tokens)
    node = parser.or_expr()
    if parser.peek() is not None:
        raise QuerySyntaxError(f"unexpected {parser.peek()!r}")
    return node
