"""Embed every chunk of a corpus. This is the slow part: minutes, once.

Threads, although threads did nothing for indexing in lab 05. The difference is
where the time goes: tokenizing is Python code and holds the GIL, the network is
C++ code and ONNX Runtime lets the GIL go while it runs. So here every thread
really has a CPU core of its own.
"""

from __future__ import annotations

import os
import threading
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from findex.semantic.chunks import Chunks
from findex.semantic.model import DIMENSIONS, Embedder
from findex.semantic.vectors import Matrix

BLOCK = 32  # chunks per task: small enough for a smooth progress bar


def default_threads() -> int:
    """One per physical core. The two hyper-threads of a core share its vector
    units, and vector arithmetic is all this program does."""
    return max(1, (os.cpu_count() or 2) // 2)


def embed_chunks(
    chunks: Chunks,
    embedder: Embedder,
    folder: Path,
    threads: int = 0,
    on_chunks: Callable[[int], None] | None = None,
) -> Matrix:
    """One row per chunk, every row a unit vector.

    Every finished row is also written to a file in `folder`, so an interrupted run
    goes on where it stopped. The file name contains a checksum of the input, so
    other chunks get another file.
    """
    rows: Matrix = np.zeros((len(chunks), DIMENSIONS), np.float32)
    checksum = zlib.crc32(chunks.pieces.tobytes())
    part_file = folder / f"vectors-{checksum:08x}.part"
    if part_file.is_file() and part_file.stat().st_size == rows.nbytes:
        rows = np.fromfile(part_file, np.float32).reshape(rows.shape)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        rows.tofile(part_file)

    # A finished row has the length 1. One that was never written is all zeros, one
    # that was cut off in the middle of writing is shorter.
    lengths = np.linalg.norm(rows, axis=1)
    todo = np.flatnonzero(np.abs(lengths - 1) > 1e-5)
    if on_chunks is not None:
        on_chunks(len(rows) - len(todo))  # finished by an earlier run

    lock = threading.Lock()
    # `with` closes the file also after an error: Windows cannot delete an open one
    with part_file.open("r+b") as file:

        def work(block: NDArray[np.intp]) -> int:
            for i in block.tolist():
                rows[i] = embedder.embed(chunks[i])
                with lock:  # the threads share one position in the file
                    file.seek(i * rows.strides[0])
                    file.write(rows[i].tobytes())
            return len(block)

        blocks = [todo[at : at + BLOCK] for at in range(0, len(todo), BLOCK)]
        _in_threads(work, blocks, threads or default_threads(), on_chunks)
    part_file.unlink()
    return rows


def _in_threads(
    work: Callable[[NDArray[np.intp]], int],
    blocks: list[NDArray[np.intp]],
    threads: int,
    on_chunks: Callable[[int], None] | None,
) -> None:
    with ThreadPoolExecutor(threads) as pool:
        try:
            for done in as_completed([pool.submit(work, b) for b in blocks]):
                count = done.result()
                if on_chunks is not None:
                    on_chunks(count)
        except BaseException:  # Ctrl+C too: finish what is running, start no more
            pool.shutdown(wait=True, cancel_futures=True)
            raise
