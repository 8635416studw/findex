"""Lab 02, M3: save and load the index in two formats.

1. pickle
   One call, keeps every Python object as it is. BUT: never `load` a pickle
   file you did not create yourself. Unpickling can call any function the file
   names (via __reduce__), e.g. os.system("..."), so a downloaded .pkl can run
   arbitrary code on your machine the moment you load it.

2. binary (our own format, built on array('I'))
   [8 bytes]  magic  b"FINDEX1\\n"
   [8 bytes]  header length H (little-endian unsigned int)
   [H bytes]  JSON header: doc lengths, doc metadata, and for every term
              its offset and count inside the data block
   [rest]     data block: one long array('I'); for each term first its
              doc_ids, then its tfs (4 bytes per number, little-endian)
   Loading it only ever reads numbers and JSON, so it cannot run code.
   It loads into the "array" representation. Positions are not stored.
"""

from __future__ import annotations

import json
import pickle
import struct
import sys
from array import array
from pathlib import Path

from findex.index import DocMeta, Index

MAGIC = b"FINDEX1\n"
FORMATS = ("auto", "pickle", "binary")


def _resolve(path: Path, fmt: str) -> str:
    if fmt != "auto":
        return fmt
    return "pickle" if path.suffix == ".pkl" else "binary"


def save(index: Index, path: Path | str, fmt: str = "auto") -> str:
    """Save `index` to `path`. Returns the format actually used."""
    path = Path(path)
    fmt = _resolve(path, fmt)
    if fmt == "pickle":
        with path.open("wb") as f:
            pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)
    elif fmt == "binary":
        _save_binary(index, path)
    else:
        raise ValueError(f"unknown format {fmt!r}")
    return fmt


def load(path: Path | str) -> Index:
    """Load an index, detecting the format from the first bytes of the file."""
    path = Path(path)
    with path.open("rb") as f:
        head = f.read(len(MAGIC))
    if head == MAGIC:
        return _load_binary(path)
    # SECURITY: pickle.load executes code chosen by whoever wrote the file.
    # Only load pickle files that you built yourself on this machine.
    with path.open("rb") as f:
        index = pickle.load(f)
    if not isinstance(index, Index):
        raise TypeError(f"{path} does not contain a findex Index")
    return index


def _save_binary(index: Index, path: Path) -> None:
    if index.has_positions:
        raise ValueError("binary format does not store positions; use pickle")
    data = array("I")
    terms: list[list[object]] = []
    for term in index.postings:
        ids, tfs = index.doc_ids(term), index.tfs(term)
        terms.append([term, len(data), len(ids)])
        data.extend(ids)
        data.extend(tfs)
    header = {
        "version": 1,
        "n_docs": index.n_docs,
        "doc_lengths": [index.doc_lengths[i] for i in range(index.n_docs)],
        "doc_meta": [
            [index.doc_meta[i].path, index.doc_meta[i].title]
            for i in range(index.n_docs)
        ],
        "terms": terms,
    }
    header_bytes = json.dumps(header, ensure_ascii=False).encode("utf-8")
    if sys.byteorder != "little":
        data.byteswap()
    with path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        data.tofile(f)


def _load_binary(path: Path) -> Index:
    with path.open("rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"{path} is not a findex binary index")
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len).decode("utf-8"))
        data = array("I")
        if data.itemsize != 4:
            raise RuntimeError("array('I') is not 4 bytes on this platform")
        data.frombytes(f.read())
    if sys.byteorder != "little":
        data.byteswap()

    postings: dict[str, object] = {}
    for term, offset, count in header["terms"]:
        postings[term] = (
            data[offset : offset + count],
            data[offset + count : offset + 2 * count],
        )
    doc_lengths = dict(enumerate(header["doc_lengths"]))
    doc_meta = {i: DocMeta(p, t) for i, (p, t) in enumerate(header["doc_meta"])}
    return Index(postings, doc_lengths, doc_meta, "array", False)
