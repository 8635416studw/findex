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
              doc_ids, then its tfs, then (if the index has positions) all
              its positions one posting after another (4 bytes per number,
              little-endian)
   Loading it only ever reads numbers and JSON, so it cannot run code.
   It loads into the "array" representation. Version 1 files (lab 02, no
   positions) still load.
"""

from __future__ import annotations

import json
import pickle
import struct
import sys
from array import array
from pathlib import Path
from typing import Any, Literal

from findex.index import DocMeta, Index
from findex.timing import timed

MAGIC = b"FINDEX1\n"
Format = Literal["auto", "pickle", "binary"]
FORMATS: tuple[Format, ...] = ("auto", "pickle", "binary")


def _resolve(path: Path, fmt: Format) -> Format:
    if fmt != "auto":
        return fmt
    return "pickle" if path.suffix == ".pkl" else "binary"


def save(index: Index, path: Path | str, fmt: Format = "auto") -> Format:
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


@timed
def load(path: Path | str) -> Index:
    """Load an index, detecting the format from the first bytes of the file."""
    path = Path(path)
    with path.open("rb") as f:
        head = f.read(len(MAGIC))
    try:
        if head == MAGIC:
            return _load_binary(path)
        # SECURITY: pickle.load executes code chosen by whoever wrote the file.
        # Only load pickle files that you built yourself on this machine.
        with path.open("rb") as f:
            index = pickle.load(f)
    except OSError:
        raise  # missing file, no permission: keep the clear OS message
    except Exception as exc:  # pickle/json/struct can raise many types
        raise ValueError(f"{path} is not a valid findex index ({exc})") from exc
    if not isinstance(index, Index):
        raise TypeError(f"{path} does not contain a findex Index")
    return index


def _save_binary(index: Index, path: Path) -> None:
    data = array("I")
    terms: list[list[object]] = []
    for term in index.postings:
        ids, tfs = index.doc_ids(term), index.tfs(term)
        positions = index.positions_flat(term)
        terms.append([term, len(data), len(ids), len(positions)])
        data.extend(ids)
        data.extend(tfs)
        data.extend(positions)
    header = {
        "version": 2,
        "positions": index.has_positions,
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
        header: dict[str, Any] = json.loads(f.read(header_len).decode("utf-8"))
        data = array("I")
        if data.itemsize != 4:
            raise RuntimeError("array('I') is not 4 bytes on this platform")
        data.frombytes(f.read())
    if sys.byteorder != "little":
        data.byteswap()

    has_positions = bool(header.get("positions", False))
    postings: dict[str, object] = {}
    for entry in header["terms"]:
        term, offset, count = entry[0], entry[1], entry[2]
        ids = data[offset : offset + count]
        tfs = data[offset + count : offset + 2 * count]
        if has_positions:
            start = offset + 2 * count
            postings[term] = (ids, tfs, data[start : start + entry[3]])
        else:
            postings[term] = (ids, tfs)
    lengths: list[int] = header["doc_lengths"]
    doc_lengths = dict(enumerate(lengths))
    doc_meta = {i: DocMeta(p, t) for i, (p, t) in enumerate(header["doc_meta"])}
    return Index(postings, doc_lengths, doc_meta, "array", has_positions)
