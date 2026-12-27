"""Lab 05: build the index in parallel (map-reduce).

    paths ──split──> chunk 0, chunk 1, ...     (just lists of file paths)
    map:    build_partial(chunk)  -> PartialIndex   (runs in a worker)
    reduce: merge(partials)       -> Index          (runs in the parent)

The same build_partial and merge run under three executors:

  * "serial"     a plain loop in this process (one chunk, no pool at all)
  * "threads"    concurrent.futures.ThreadPoolExecutor
  * "processes"  concurrent.futures.ProcessPoolExecutor with the "spawn" start
                 method (the only one on Windows, and the safest everywhere)

Rules that make the process version work:

  * Workers get PATHS, not documents: a path costs a few bytes to pickle, a
    document costs its whole text. Each worker reads its own files.
  * Everything sent to a worker must pickle, so the worker function is a
    module-level `def` (a lambda or a nested function cannot be pickled).
  * The result coming back is compact: array('I') of numbers, not objects.
  * doc_ids are unique across the corpus: chunk i gets the range that starts
    at the position of its first file, before any worker runs. A file that
    is skipped (bad UTF-8) leaves a hole in its range and merge closes the
    holes, so the result is the same index as lab 04, byte for byte, for any
    executor and any number of workers.
  * A worker that raises makes the whole build fail with IndexBuildError,
    whose __cause__ is the worker's own exception and traceback. Chunks not
    started yet are cancelled; nothing waits forever.
"""

from __future__ import annotations

import functools
import logging
import multiprocessing
import os
import sys
import time
from array import array
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import (
    Executor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
)
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from findex.corpus import documents_from_paths
from findex.index import DocMeta, Index, count_tokens, make_title

log = logging.getLogger(__name__)

ExecutorName = Literal["serial", "threads", "processes"]
EXECUTORS: tuple[ExecutorName, ...] = ("serial", "threads", "processes")
# processes won on the author's machine, so they are the default (measured in
# docs/lab-reports.md, lab 05)
DEFAULT_EXECUTOR: ExecutorName = "processes"
# more chunks than workers: a worker that finishes early takes the next chunk,
# so one slow chunk does not keep the others idle (load balancing)
CHUNKS_PER_WORKER = 2
# Windows cannot wait on more than 61 worker processes
_MAX_PROCESS_WORKERS = 61

Tick = Callable[[], None]


@dataclass(frozen=True, slots=True)
class Chunk:
    """One unit of work: some file paths and the first doc_id reserved for them."""

    number: int
    start: int
    paths: tuple[Path, ...]
    positions: bool = False


@dataclass(slots=True)
class PartialIndex:
    """The index of one chunk. Postings use the "array" layout of lab 02.

    postings: term -> (doc_ids, tfs) or (doc_ids, tfs, positions), all
    array('I'); doc_ids start at `start` and grow by one per document read.
    """

    start: int
    postings: dict[str, tuple[array[int], ...]]
    doc_lengths: array[int]
    paths: list[str]
    titles: list[str]
    has_positions: bool = False
    # (process id, CPU seconds that process has used so far); set by run_chunk
    worker_cpu: tuple[int, float] | None = None

    @property
    def num_docs(self) -> int:
        return len(self.doc_lengths)


@dataclass(frozen=True, slots=True)
class BuildStats:
    executor: ExecutorName
    workers: int
    chunks: int
    map_s: float  # wall time until every chunk was built
    merge_s: float  # wall time of the (serial) merge
    worker_cpu_s: float = 0.0  # CPU of worker PROCESSES (threads count as ours)
    worker_pids: tuple[int, ...] = field(default=())


class IndexBuildError(RuntimeError):
    """A worker failed. `__cause__` holds its exception and traceback."""

    def __init__(self, chunk: Chunk, exc: BaseException) -> None:
        first = chunk.paths[0] if chunk.paths else "-"
        super().__init__(
            f"worker failed on chunk {chunk.number} "
            f"({len(chunk.paths)} files, first: {first}): "
            f"{type(exc).__name__}: {exc}"
        )
        self.chunk = chunk


# ---------------- map: one chunk ----------------


def build_partial(
    doc_paths: Sequence[Path],
    start: int = 0,
    positions: bool = False,
    on_path: Tick | None = None,
) -> PartialIndex:
    """Index the given files. Module level, so a process pool can run it."""
    postings: dict[str, tuple[array[int], ...]] = {}
    lengths: array[int] = array("I")
    paths: list[str] = []
    titles: list[str] = []
    doc_id = start
    width = 3 if positions else 2
    for path in doc_paths:
        for doc in documents_from_paths((path,)):
            counts, where, length = count_tokens(doc.text, positions)
            for term, tf in counts.items():
                arrays = postings.get(term)
                if arrays is None:
                    # (doc_ids, tfs) or (doc_ids, tfs, positions)
                    arrays = tuple(array("I") for _ in range(width))
                    postings[term] = arrays
                arrays[0].append(doc_id)
                arrays[1].append(tf)
                if where is not None:
                    arrays[2].extend(where[term])
            lengths.append(length)
            paths.append(doc.location)
            titles.append(doc.title or make_title(doc.text, doc.path))
            doc_id += 1
        if on_path is not None:
            on_path()
    return PartialIndex(start, postings, lengths, paths, titles, positions)


def run_chunk(chunk: Chunk, on_path: Tick | None = None) -> PartialIndex:
    """What a worker runs: build one chunk and report this process's CPU time."""
    part = build_partial(chunk.paths, chunk.start, chunk.positions, on_path)
    # process_time() = CPU of the WHOLE process since it started, including
    # its start-up and imports; the parent keeps the largest value per pid
    part.worker_cpu = (os.getpid(), time.process_time())
    return part


Worker = Callable[[Chunk, Tick | None], PartialIndex]


# ---------------- reduce: merge ----------------


def merge(partials: Iterable[PartialIndex]) -> Index:
    """Join partial indexes into one Index (always runs serially).

    Partials are taken in doc_id order. Each one is shifted so its documents
    follow the previous ones without holes, and every postings list stays
    sorted by doc_id because later chunks only ever append bigger ids.
    """
    postings: dict[str, tuple[array[int], ...]] = {}
    doc_lengths: dict[int, int] = {}
    doc_meta: dict[int, DocMeta] = {}
    has_positions: bool | None = None
    offset = 0
    for part in sorted(partials, key=lambda p: p.start):
        if has_positions is None:
            has_positions = part.has_positions
        elif part.has_positions != has_positions:
            raise ValueError("cannot merge partials with and without positions")
        shift = offset - part.start
        for term, arrays in part.postings.items():
            ids = (
                arrays[0] if shift == 0 else array("I", [d + shift for d in arrays[0]])
            )
            existing = postings.get(term)
            if existing is None:
                # copy, so merging the same partials twice gives the same result
                postings[term] = (array("I", ids), *(array("I", a) for a in arrays[1:]))
            else:
                existing[0].extend(ids)
                for target, source in zip(existing[1:], arrays[1:], strict=True):
                    target.extend(source)
        for i, length in enumerate(part.doc_lengths):
            doc_id = offset + i
            doc_lengths[doc_id] = length
            doc_meta[doc_id] = DocMeta(part.paths[i], part.titles[i])
        offset += part.num_docs
    return Index(
        postings=dict(postings),
        doc_lengths=doc_lengths,
        doc_meta=doc_meta,
        representation="array",
        has_positions=bool(has_positions),
    )


# ---------------- splitting and running ----------------


def resolve_workers(workers: int) -> int:
    """0 (or less) means "one per CPU": os.cpu_count()."""
    return workers if workers > 0 else (os.cpu_count() or 1)


def make_chunks(paths: Sequence[Path], n: int, positions: bool = False) -> list[Chunk]:
    """Split `paths` into at most `n` contiguous chunks of nearly equal size."""
    if not paths:
        return []
    n = max(1, min(n, len(paths)))
    size, extra = divmod(len(paths), n)
    chunks: list[Chunk] = []
    start = 0
    for number in range(n):
        count = size + (1 if number < extra else 0)
        chunk_paths = tuple(paths[start : start + count])
        chunks.append(Chunk(number, start, chunk_paths, positions))
        start += count
    return chunks


def _make_pool(executor: ExecutorName, workers: int) -> Executor:
    if executor == "threads":
        return ThreadPoolExecutor(max_workers=workers, thread_name_prefix="findex")
    if sys.platform == "win32":
        workers = min(workers, _MAX_PROCESS_WORKERS)
    # spawn = a fresh interpreter per worker that imports this module again.
    # That is why the code that starts a build must sit behind
    # `if __name__ == "__main__":` (or in a function only called from there).
    return ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    )


def _run_pool(
    chunks: list[Chunk],
    executor: ExecutorName,
    workers: int,
    progress: Callable[[int], None] | None,
    worker: Worker,
) -> list[PartialIndex]:
    # threads share our memory, so they can move the progress bar file by
    # file; a process can only report when its whole chunk comes back
    tick: Tick | None = None
    if executor == "threads" and progress is not None:
        tick = functools.partial(progress, 1)

    results: dict[int, PartialIndex] = {}
    pool = _make_pool(executor, workers)
    try:
        futures: dict[Future[PartialIndex], Chunk] = {
            pool.submit(worker, chunk, tick): chunk for chunk in chunks
        }
        for future in as_completed(futures):
            chunk = futures[future]
            try:
                results[chunk.number] = future.result()
            except Exception as exc:
                # the worker's own traceback travels along as exc.__traceback__
                # (threads) or as exc.__cause__ (processes: _RemoteTraceback)
                raise IndexBuildError(chunk, exc) from exc
            if executor == "processes" and progress is not None:
                progress(len(chunk.paths))
    except BaseException:
        # do not start the chunks still waiting; running ones finish quickly
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return [results[c.number] for c in chunks]


def build_parallel(
    paths: Sequence[Path],
    executor: ExecutorName = DEFAULT_EXECUTOR,
    workers: int = 0,
    positions: bool = False,
    progress: Callable[[int], None] | None = None,
    worker: Worker = run_chunk,
) -> tuple[Index, BuildStats]:
    """Build the index of `paths` with the chosen executor.

    progress(n) is called with the number of files just finished.
    Returns the index and the timings (map phase, merge phase).
    """
    if executor not in EXECUTORS:
        raise ValueError(f"unknown executor {executor!r}")
    workers = 1 if executor == "serial" else resolve_workers(workers)
    n_chunks = 1 if executor == "serial" else workers * CHUNKS_PER_WORKER
    chunks = make_chunks(paths, n_chunks, positions)

    t0 = time.perf_counter()
    if executor == "serial":
        partials: list[PartialIndex] = []
        tick = None if progress is None else functools.partial(progress, 1)
        for chunk in chunks:
            try:
                partials.append(worker(chunk, tick))
            except Exception as exc:
                raise IndexBuildError(chunk, exc) from exc
    else:
        partials = _run_pool(chunks, executor, workers, progress, worker)
    t1 = time.perf_counter()
    index = merge(partials)
    t2 = time.perf_counter()

    cpu_by_pid: dict[int, float] = {}
    if executor == "processes":
        for part in partials:
            if part.worker_cpu is not None:
                pid, cpu = part.worker_cpu
                cpu_by_pid[pid] = max(cpu, cpu_by_pid.get(pid, 0.0))
    stats = BuildStats(
        executor=executor,
        workers=workers,
        chunks=len(chunks),
        map_s=t1 - t0,
        merge_s=t2 - t1,
        worker_cpu_s=sum(cpu_by_pid.values()),
        worker_pids=tuple(sorted(cpu_by_pid)),
    )
    log.info(
        "built %d docs with %s x%d (%d chunks): map %.2f s, merge %.2f s",
        index.num_docs,
        executor,
        workers,
        len(chunks),
        stats.map_s,
        stats.merge_s,
    )
    return index, stats


def gil_enabled() -> bool:
    """sys._is_gil_enabled() on 3.13+, True on older versions (always a GIL)."""
    check: Any = getattr(sys, "_is_gil_enabled", None)
    return True if check is None else bool(check())
