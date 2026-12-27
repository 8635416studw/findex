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
   Version 1 files (lab 02, no positions) still load.

Lab 08: the data block is not cut into arrays any more. It stays one NumPy array
(block.py), read into memory or, with mmap=True, left in the file. Files from
the earlier labs load as before; new ones have a few spaces after the JSON, so
that the numbers start at a multiple of 8 bytes, where the CPU likes them.
"""

from __future__ import annotations

import json
import pickle
import struct
from pathlib import Path
from typing import Any, Literal

import numpy as np

from findex.block import Ints, PostingsBlock
from findex.index import DocMeta, Index
from findex.timing import timed

MAGIC = b"FINDEX1\n"
ALIGN = 8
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
def load(path: Path | str, mmap: bool = False) -> Index:
    """Load an index, detecting the format from the first bytes of the file.

    mmap=True leaves the postings in the file and reads them page by page when a
    query needs them. That starts faster, and several processes with the same
    index share one copy of it. But Windows does not let anybody replace or
    delete the file until the index is closed, so it is not the default.
    """
    path = Path(path)
    with path.open("rb") as f:
        head = f.read(len(MAGIC))
    try:
        if head == MAGIC:
            return _load_binary(path, mmap)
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
    block = index.block
    header = {
        "version": 2,
        "positions": index.has_positions,
        "n_docs": index.n_docs,
        "doc_lengths": [index.doc_lengths[i] for i in range(index.n_docs)],
        "doc_meta": [
            [index.doc_meta[i].path, index.doc_meta[i].title]
            for i in range(index.n_docs)
        ],
        "terms": [[term, *place] for term, place in block.table.items()],
    }
    header_bytes = json.dumps(header, ensure_ascii=False).encode("utf-8")
    header_bytes += b" " * (-len(header_bytes) % ALIGN)
    with path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(block.data.astype("<i4", copy=False).tobytes())


def _load_binary(path: Path, mmap: bool) -> Index:
    with path.open("rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"{path} is not a findex binary index")
        (header_len,) = struct.unpack("<Q", f.read(8))
        header: dict[str, Any] = json.loads(f.read(header_len).decode("utf-8"))
        data_at = f.tell()
        # an empty file part cannot be mapped, and in files from the earlier
        # labs the numbers may start at any byte, which makes NumPy slower
        if mmap and data_at % 4 == 0 and path.stat().st_size > data_at:
            data: Ints = np.memmap(path, dtype="<i4", mode="r", offset=data_at)
        else:
            data = np.frombuffer(f.read(), dtype="<i4")

    # [term, start, documents, positions]
    terms: list[Any] = header["terms"]
    if terms and len(terms[0]) == 3:  # version 1 files have no positions
        terms = [[*term, 0] for term in terms]
    table = {term: (at, n, positions) for term, at, n, positions in terms}
    lengths: list[int] = header["doc_lengths"]
    return Index(
        PostingsBlock(table, data),
        doc_lengths=dict(enumerate(lengths)),
        doc_meta={i: DocMeta(p, t) for i, (p, t) in enumerate(header["doc_meta"])},
        representation="numpy",
        has_positions=bool(header.get("positions", False)),
    )
