"""The vectors of a corpus: on disk, in memory, and searched.

    index.vectors.npy  E, float32 [chunks, 384], every row a unit vector
    index.chunks.npy   int32 [chunks, 3]: doc_id, first and last character
    index.vectors.json which model made them, and for which index

Cosine similarity of two vectors is their dot product divided by both lengths.
All lengths here are 1, so the similarity of a query q to EVERY chunk is one
matrix product: E @ q. That is brute force, and for 43,000 chunks it takes a few
milliseconds. (For many millions one would need an approximate index like HNSW.)
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from findex.block import Ints
from findex.corpus import corpus_path
from findex.index import Index
from findex.rank import top_k

Matrix = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class Match:
    """A document, by its closest chunk."""

    doc_id: int
    similarity: float  # cosine: 1 = same direction, 0 = unrelated
    start: int  # the characters of the document that this chunk covers
    end: int


class Vectors:
    """`where` has to be sorted by doc_id: chunks of one document are neighbours."""

    def __init__(self, matrix: Matrix, where: Ints, model: str) -> None:
        if len(matrix) != len(where):
            raise ValueError(f"{len(matrix)} vectors but {len(where)} chunks")
        self.matrix = np.asarray(matrix)  # of a mapped file: a plain view of it
        self.where = where
        self.model = model
        # row number of the first chunk of every document
        self.first = np.flatnonzero(np.diff(where[:, 0], prepend=-1))
        self.docs = where[self.first, 0]

    def __len__(self) -> int:
        return len(self.matrix)

    @property
    def num_docs(self) -> int:
        return len(self.first)

    def nearest(
        self, query: Matrix, k: int, ruled_out: NDArray[np.bool_] | None = None
    ) -> list[Match]:
        """The k documents whose best chunk is closest to the query vector."""
        if not len(self):
            return []
        similarity = self.matrix @ query  # all chunks at once
        # the maximum of every document's group of rows, without a Python loop
        best = np.maximum.reduceat(similarity, self.first)
        if ruled_out is not None:
            best[ruled_out[self.docs]] = -np.inf
            k = min(k, int(np.isfinite(best).sum()))
        top = top_k(best, k) if k else np.empty(0, dtype=np.intp)
        top = top[np.argsort(-best[top], kind="stable")][:k]
        ends = np.append(self.first[1:], len(self))
        matches: list[Match] = []
        for group in top.tolist():
            rows = slice(self.first[group], ends[group])
            row = rows.start + int(similarity[rows].argmax())
            doc_id, start, end = self.where[row].tolist()
            matches.append(Match(doc_id, float(similarity[row]), start, end))
        return matches


# ---------------- files next to the index ----------------


def files_of(index_path: Path) -> tuple[Path, Path, Path]:
    """index.bin -> index.vectors.npy, index.chunks.npy, index.vectors.json"""
    return (
        index_path.with_suffix(".vectors.npy"),
        index_path.with_suffix(".chunks.npy"),
        index_path.with_suffix(".vectors.json"),
    )


def fingerprint(index: Index) -> int:
    """Changes when documents are added, removed or come in another order."""
    return zlib.crc32(index.doc_len.tobytes())


def save_vectors(vectors: Vectors, index: Index, index_path: Path) -> Path:
    matrix_file, where_file, about_file = files_of(index_path)
    np.save(matrix_file, vectors.matrix)
    np.save(where_file, vectors.where)
    about = {
        "model": vectors.model,
        "chunks": len(vectors),
        "documents": vectors.num_docs,
        "index": fingerprint(index),
    }
    about_file.write_text(json.dumps(about, indent=2) + "\n", encoding="utf-8")
    return matrix_file


def load_vectors(index: Index, index_path: Path) -> Vectors:
    """The matrix stays in its file (mmap) and is shared by all processes."""
    matrix_file, where_file, about_file = files_of(index_path)
    about: dict[str, Any] = json.loads(about_file.read_text(encoding="utf-8"))
    if about["index"] != fingerprint(index):
        raise ValueError(
            f"{matrix_file} was made for another index: run `findex embed` again"
        )
    return Vectors(
        np.load(matrix_file, mmap_mode="r"), np.load(where_file), about["model"]
    )


def has_vectors(index_path: Path) -> bool:
    return all(path.is_file() for path in files_of(index_path))


# ---------------- a small copy that can travel ----------------


def pack(vectors: Vectors, index: Index, out: Path) -> None:
    """Everything in one file, one byte per number instead of four.

    Embedding a corpus takes minutes on a laptop and would take far longer on a
    free build server, so the result travels in the repository. Two things make
    that possible. A number of a unit vector is always small, so 255 steps are
    enough for it. And chunks point to file names, because doc_ids depend on the
    order in which an operating system lists a folder.
    """
    scale = float(np.abs(vectors.matrix).max()) / 127
    names = [corpus_path(index.doc_meta[d].path) for d in range(index.num_docs)]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        vectors=np.rint(vectors.matrix / scale).astype(np.int8),
        scale=np.float32(scale),
        where=vectors.where,
        names=np.array(names),
        model=np.array(vectors.model),
    )


def unpack(packed: Path, index: Index) -> Vectors:
    """The packed vectors for the documents of `index`, whatever their order."""
    with np.load(packed) as data:  # without allow_pickle: only numbers and text
        small: NDArray[np.int8] = data["vectors"]
        where: Ints = data["where"].copy()
        names: list[str] = data["names"].tolist()
        scale, model = np.float32(data["scale"]), str(data["model"])
    ids = {corpus_path(meta.path): doc_id for doc_id, meta in index.doc_meta.items()}
    here = np.array([ids.get(name, -1) for name in names], dtype=np.int32)
    where[:, 0] = here[where[:, 0]]
    rows = np.flatnonzero(where[:, 0] >= 0)  # documents this index has
    rows = rows[np.argsort(where[rows, 0], kind="stable")]
    matrix: Matrix = small[rows].astype(np.float32) * scale
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return Vectors(matrix, where[rows], model)
