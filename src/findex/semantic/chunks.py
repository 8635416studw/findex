"""Documents -> chunks: passages short enough for the embedding model.

One vector for a whole FAQ of 15,000 words would be an average of everything in
it, close to nothing in particular. So a document is cut into chunks, each chunk
gets its own vector, and a document is as good as its best chunk.

    [CLS] title | body pieces 0..221   [SEP]     a chunk is at most 256 pieces,
    [CLS] title | body pieces 190..411 [SEP]     because the model reads no more

The title stands in front of every chunk, so a passage from the middle of a post
still says what the post is about. Neighbours share 32 pieces, so a sentence on
the border is whole in at least one of them.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from findex.index import Index
from findex.posts import body_start
from findex.semantic.wordpiece import WordPiece
from findex.snippets import read_document

MODEL_READS = 256  # pieces, [CLS] and [SEP] included
MAX_TITLE = 32
OVERLAP = 32
# Some posts carry whole pictures as uuencoded text: lines of an M and 60 more
# characters between " " and "`". That is not language, and it would become
# thousands of useless chunks. Nor is anything with 50 characters and no space.
_ENCODED = re.compile(r"^M[ -`]{50,60}$|\S{50,}", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class Chunks:
    """All chunks of an index, in document order.

    where[i] = (doc_id, start, end): which characters of which document
    pieces[first[i] : first[i + 1]] = the numbers the model reads for chunk i
    """

    where: NDArray[np.int32]
    pieces: NDArray[np.int32]
    first: NDArray[np.int64]

    def __len__(self) -> int:
        return len(self.where)

    def __getitem__(self, i: int) -> NDArray[np.int32]:
        return self.pieces[self.first[i] : self.first[i + 1]]


def cut(
    title: str, text: str, tokenizer: WordPiece
) -> Iterator[tuple[list[int], int, int]]:
    """One document -> (pieces, start, end) per chunk. Always at least one."""
    begin = body_start(text)
    # spaces of the same length keep every later position where it was
    body = _ENCODED.sub(lambda m: " " * len(m.group()), text[begin:])
    head = tokenizer.encode(title)[:MAX_TITLE]
    ids, spans = tokenizer.encode_with_spans(body)
    room = MODEL_READS - 2 - len(head)
    for at in range(0, max(1, len(ids) - OVERLAP), room - OVERLAP):
        part = spans[at : at + room]
        start, end = (part[0][0], part[-1][1]) if part else (0, 0)
        yield head + ids[at : at + room], begin + start, begin + end


def cut_index(
    index: Index,
    tokenizer: WordPiece,
    on_document: Callable[[], None] | None = None,
) -> Chunks:
    """Cut every document of an index. Reads the texts from the corpus again."""
    where: list[tuple[int, int, int]] = []
    pieces: list[NDArray[np.int32]] = []
    for doc_id, meta in index.doc_meta.items():
        for ids, start, end in cut(meta.title, read_document(meta.path), tokenizer):
            where.append((doc_id, start, end))
            pieces.append(np.array(ids, dtype=np.int32))
        if on_document is not None:
            on_document()
    first = np.zeros(len(pieces) + 1, dtype=np.int64)
    np.cumsum([len(p) for p in pieces], out=first[1:])
    return Chunks(
        where=np.array(where, dtype=np.int32).reshape(-1, 3),
        pieces=np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int32),
        first=first,
    )
