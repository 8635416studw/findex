"""M2: a streaming tokenizer.

Pipeline for every text:
  1. unicodedata.normalize("NFC", text)  -> "e" + combining accent becomes "é"
  2. text.casefold()                     -> stronger than lower(): "Straße" -> "strasse"
  3. re.finditer(WORD_RE, text)          -> yields matches one by one
                                            (findall would build a full list)

Token policy (what counts as one word):
  * Letters of any script (Latin, Cyrillic, ...) and digits form words.
    Underscore is NOT part of a word.
  * Apostrophes INSIDE a word are kept: "п'ять", "don't", "o'clock".
    All apostrophe variants (' ’ ʼ) are turned into the plain ' so that
    "п’ять" and "п'ять" are the same token. An apostrophe at the edge
    of a word ('quoted') is dropped.
  * Hyphens INSIDE a word are kept: "будь-який", "well-known".
    A hyphen at the edge or standing alone ("-", "--") is dropped.
  * Digits are kept as tokens: "2024", "covid19", "3.14" -> "3", "14".
  * Combining marks that NFC cannot merge (for example the stress mark
    on Cyrillic "о́") stay inside the word instead of splitting it.
"""

from __future__ import annotations

import functools
import re
import unicodedata
from collections.abc import Iterator

# One "word character": a letter or digit (\w without "_" and without ʼ,
# which Unicode counts as a letter but we treat as an apostrophe),
# or a combining mark (U+0300–U+036F) such as a stress accent.
_CHAR = r"(?:[^\W_ʼ]|[\u0300-\u036f])"
_JOINER = r"['’ʼ\-]"
# A word: chars, optionally joined by single apostrophes or hyphens.
WORD_RE = re.compile(rf"{_CHAR}+(?:{_JOINER}{_CHAR}+)*")

_APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'"})


def normalize(text: str) -> str:
    """NFC + casefold. Kept separate so it can be tested on its own."""
    return unicodedata.normalize("NFC", text).casefold()


def tokenize(text: str) -> Iterator[str]:
    """Yield normalized tokens from `text` one at a time."""
    for match in WORD_RE.finditer(normalize(text)):
        yield match.group().translate(_APOSTROPHES)


def token_list(text: str) -> list[str]:
    """The same tokens as tokenize(text), all at once and twice as fast (lab 08).

    findall runs the loop over the matches in C, without a match object and a
    generator step per token, and the apostrophes are unified once per text
    instead of once per token. The price is a list, so this is for one document
    at a time (a few KB), never for the whole corpus.
    """
    text = normalize(text)
    for variant in "’ʼ":
        text = text.replace(variant, "'")
    return WORD_RE.findall(text)


def tokenize_with_offsets(text: str) -> Iterator[tuple[str, int, int]]:
    """Like tokenize, but also yields (start, end) offsets in the normalized text.

    Offsets will be useful later for phrase search.
    """
    for match in WORD_RE.finditer(normalize(text)):
        yield match.group().translate(_APOSTROPHES), match.start(), match.end()


def find_terms(text: str, terms: frozenset[str]) -> Iterator[tuple[str, int, int]]:
    """Only those tokens of tokenize_with_offsets(text) that are in `terms`.

    Lab 08: after the scorer moved to NumPy, 80% of a result page went into
    visiting every word of ten posts to mark the few that were searched for. This
    lets the regex engine jump from one possible match to the next, in C.
    """
    if terms:
        for match in _finder(terms).finditer(normalize(text)):
            yield match.group().translate(_APOSTROPHES), match.start(), match.end()


@functools.lru_cache(maxsize=256)
def _finder(terms: frozenset[str]) -> re.Pattern[str]:
    """Matches the terms, but only as whole words: `car` is not in `scar`, `cart`
    or `side-car`. The letters come first and the checks after them, because the
    engine can search quickly for a first letter, not for a condition."""
    words = [re.escape(term).replace("'", "['’ʼ]") for term in sorted(terms)]
    one_of = "|".join(
        rf"{word}(?<!{_CHAR}{word})(?<!{_CHAR}{_JOINER}{word})" for word in words
    )
    return re.compile(rf"(?:{one_of})(?!{_CHAR})(?!{_JOINER}{_CHAR})")
