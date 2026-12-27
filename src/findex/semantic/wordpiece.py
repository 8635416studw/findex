"""Text -> numbers, the way the embedding model was taught to read it.

findex.tokenize cuts a text into words, any words. A neural network has a fixed
vocabulary instead: 30,522 entries, one per line of vocab.txt. A word that is
not in it is cut into the longest pieces that are:

    unaffordable  ->  una ##ff ##ord ##able  ->  [14477, 4246, 8551, 3085]

"##" means "this piece continues a word". So the model can read any word, even
one it never saw, and the numbers have to be exactly the ones it was trained
with. That is why this is a second tokenizer and not the one of lab 01.
"""

from __future__ import annotations

import functools
import re
import unicodedata
from pathlib import Path

UNKNOWN = 100  # [UNK] in vocab.txt
CLS, SEP = 101, 102  # the model expects [CLS] ... [SEP] around every text
MAX_WORD = 100  # longer "words" are unknown without trying

_WORD = re.compile(r"\S+")


class WordPiece:
    def __init__(self, vocab_file: Path) -> None:
        words = vocab_file.read_text(encoding="utf-8").split("\n")
        self.ids = {word: number for number, word in enumerate(words)}
        # texts repeat their words, so nearly every lookup is answered here
        self.pieces = functools.lru_cache(maxsize=200_000)(self._pieces)

    def encode(self, text: str) -> list[int]:
        return [i for word in _WORD.findall(text) for i in self.pieces(word)]

    def encode_with_spans(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """The numbers, and for each one the (start, end) of its word in `text`."""
        ids: list[int] = []
        spans: list[tuple[int, int]] = []
        for match in _WORD.finditer(text):
            pieces = self.pieces(match.group())
            ids += pieces
            spans += [match.span()] * len(pieces)
        return ids, spans

    def _pieces(self, word: str) -> tuple[int, ...]:
        """'Rock-n-Roll!' -> the numbers of rock - n - roll !"""
        out: list[int] = []
        part = ""
        for ch in simplify(word):
            if stands_alone(ch):
                out += self._longest_first(part)
                out.append(self.ids.get(ch, UNKNOWN))
                part = ""
            else:
                part += ch
        return (*out, *self._longest_first(part))

    def _longest_first(self, word: str) -> list[int]:
        """Take the longest piece that fits, again and again, left to right."""
        if len(word) > MAX_WORD:
            return [UNKNOWN]
        out: list[int] = []
        start = 0
        while start < len(word):
            prefix = "##" if start else ""
            for end in range(len(word), start, -1):
                number = self.ids.get(prefix + word[start:end])
                if number is not None:
                    out.append(number)
                    start = end
                    break
            else:  # not even one letter fits: the whole word is unknown
                return [UNKNOWN]
        return out


def simplify(word: str) -> str:
    """Lower case, without accents and invisible characters: 'Café' -> 'cafe'."""
    if word.isascii() and word.isprintable():
        return word.lower()
    # NFD writes "é" as "e" + accent, and the accent (category Mn) is dropped
    letters = unicodedata.normalize("NFD", word.lower())
    return "".join(c for c in letters if unicodedata.category(c) not in _INVISIBLE)


_INVISIBLE = {"Mn", "Cc", "Cf"}


@functools.lru_cache(maxsize=4096)
def stands_alone(ch: str) -> bool:
    """Punctuation and Chinese characters are pieces of their own."""
    if ch.isascii():
        return not ch.isalnum()
    return unicodedata.category(ch).startswith("P") or "\u4e00" <= ch <= "\u9fff"
