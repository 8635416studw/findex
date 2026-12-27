"""A stand-in for the embedding model: it "knows" a few synonyms.

Every topic is one dimension, and a text gets a 1 in the dimensions of the words
it contains. So "vehicle" and "car" have the same vector although no letter of
one word is in the other, which is all the tests of the search code need. The
real model is tested in test_model.py.
"""

import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from findex.semantic.model import DIMENSIONS
from findex.semantic.vectors import Matrix
from findex.tokenize import tokenize

TOPICS = (
    ("car", "vehicle", "engine", "tires"),
    ("shuttle", "spacecraft", "launch", "rocket"),
    ("moon", "lunar", "base"),
    ("encryption", "cipher", "secret", "key"),
    ("orbit", "station"),
)


class FakeEmbedder:
    def __init__(self) -> None:
        self.asked: list[str] = []

    def embed_query(self, text: str) -> Matrix:
        self.asked.append(text)
        return self.embed_text(text)

    def embed_text(self, text: str) -> Matrix:
        words = set(tokenize(text))
        found = [float(len(words & set(topic))) for topic in TOPICS]
        vector = np.array([*found, 0.1], dtype=np.float32)
        return vector / np.linalg.norm(vector)


class FakeModel(FakeEmbedder):
    """The same with the parts that `findex embed` needs: numbers for words."""

    def __init__(self, folder: Path | None = None) -> None:
        super().__init__()
        self.words: list[str] = []
        self.tokenizer = self

    def encode(self, text: str) -> list[int]:
        return self.encode_with_spans(text)[0]

    def encode_with_spans(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids: list[int] = []
        spans: list[tuple[int, int]] = []
        for match in re.finditer(r"\S+", text):
            self.words.append(match.group())
            ids.append(len(self.words) - 1)
            spans.append(match.span())
        return ids, spans

    def embed(self, pieces: Iterable[int]) -> Matrix:
        vector = np.zeros(DIMENSIONS, dtype=np.float32)
        small = self.embed_text(" ".join(self.words[int(i)] for i in pieces))
        vector[: len(small)] = small
        return vector

    def embed_query(self, text: str) -> Matrix:
        return self.embed(self.encode(text))
