"""Lab 05: build_partial + merge, and the three executors.

The key promise: serial, threads and processes give the SAME index as lab 04,
byte for byte, with any number of workers. The corpus here has a badly
encoded file (skipped, leaves a hole in a doc_id range) and a .jsonl file
(many documents in one path) on purpose, because those are the cases where
pre-assigned doc_id ranges could go wrong.
"""

import os
import pickle
import traceback
from pathlib import Path

import pytest
from typer.testing import CliRunner

from findex import cli
from findex.cli import app
from findex.corpus import iter_documents, iter_paths
from findex.index import Index, build_index
from findex.parallel import (
    Chunk,
    ExecutorName,
    IndexBuildError,
    PartialIndex,
    build_parallel,
    build_partial,
    gil_enabled,
    make_chunks,
    merge,
    resolve_workers,
    run_chunk,
)
from findex.store import save

runner = CliRunner()

WORDS = "space shuttle orbit engine oil car winter clipper chip key moon nasa".split()


@pytest.fixture(scope="module")
def mixed_corpus(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("mixed")
    for i in range(23):
        group = root / f"group{i % 3}"
        group.mkdir(exist_ok=True)
        words = " ".join(WORDS[(i + j) % len(WORDS)] for j in range(5 + i % 7))
        (group / f"{i:02d}.txt").write_text(
            f"Subject: doc {i}\n\n{words} {words}", encoding="utf-8"
        )
    # not valid UTF-8: iter_documents logs and skips it
    (root / "group1" / "bad.txt").write_bytes(b"Subject: x\n\n\xff\xfe broken \xff")
    (root / "group2" / "more.jsonl").write_text(
        '{"id": "a", "text": "nasa moon orbit"}\n'
        '{"id": "b", "text": "car engine"}\n'
        '{"id": "c", "text": "Київ moon"}\n',
        encoding="utf-8",
    )
    return root


def as_bytes(index: Index, tmp_path: Path, name: str) -> bytes:
    path = tmp_path / f"{name}.bin"
    save(index, path)
    return path.read_bytes()


def explode(chunk: Chunk, on_path: object = None) -> PartialIndex:
    """A worker that always fails. Module level, so a spawned process finds it."""
    raise ValueError(f"boom in chunk {chunk.number}")


# ---------------- M1: build_partial + merge ----------------


@pytest.mark.parametrize("positions", [False, True])
def test_serial_merge_is_the_lab04_index(
    mixed_corpus: Path, tmp_path: Path, positions: bool
) -> None:
    lab04 = build_index(iter_documents(mixed_corpus), "array", positions)
    paths = list(iter_paths(mixed_corpus))
    lab05 = merge([build_partial(paths, positions=positions)])
    assert lab05 == lab04
    assert lab05.num_docs == 26  # 23 txt + 3 jsonl lines, bad.txt skipped
    assert as_bytes(lab05, tmp_path, "a") == as_bytes(lab04, tmp_path, "b")


def test_chunks_cover_every_path_once() -> None:
    paths = [Path(f"{i}.txt") for i in range(10)]
    chunks = make_chunks(paths, 4)
    assert [len(c.paths) for c in chunks] == [3, 3, 2, 2]
    assert [c.start for c in chunks] == [0, 3, 6, 8]  # ranges fixed up front
    assert [p for c in chunks for p in c.paths] == paths
    assert make_chunks(paths, 50)[-1].start == 9  # never more chunks than files
    assert make_chunks([], 4) == []


def test_merge_closes_holes_left_by_skipped_files(mixed_corpus: Path) -> None:
    paths = list(iter_paths(mixed_corpus))
    partials = [run_chunk(c) for c in make_chunks(paths, 5)]
    index = merge(reversed(partials))  # order of arrival does not matter
    assert sorted(index.doc_lengths) == list(range(index.num_docs))
    for term in index:
        ids = list(index.doc_ids(term))
        assert ids == sorted(set(ids))


def test_merge_does_not_change_its_input(mixed_corpus: Path) -> None:
    partials = [run_chunk(c) for c in make_chunks(list(iter_paths(mixed_corpus)), 3)]
    assert merge(partials) == merge(partials)


def test_merge_rejects_mixed_positions(mixed_corpus: Path) -> None:
    paths = list(iter_paths(mixed_corpus))
    with pytest.raises(ValueError, match="positions"):
        merge([build_partial(paths[:2]), build_partial(paths[2:], 2, positions=True)])


def test_merge_of_nothing_is_an_empty_index() -> None:
    index = merge([])
    assert index.num_docs == 0 and len(index) == 0


def test_partial_index_survives_pickle(mixed_corpus: Path) -> None:
    part = build_partial(list(iter_paths(mixed_corpus))[:4], start=7, positions=True)
    back = pickle.loads(pickle.dumps(part))
    assert back == part
    assert back.start == 7 and back.num_docs == 4
    assert pickle.loads(pickle.dumps(build_partial)) is build_partial


# ---------------- M2: executors ----------------

CONFIGS: list[tuple[ExecutorName, int]] = [
    ("serial", 1),
    ("threads", 1),
    ("threads", 3),
    ("processes", 2),
]


@pytest.mark.parametrize(("executor", "workers"), CONFIGS)
def test_every_executor_builds_the_same_bytes(
    mixed_corpus: Path, tmp_path: Path, executor: ExecutorName, workers: int
) -> None:
    reference = build_index(iter_documents(mixed_corpus), "array", positions=True)
    paths = list(iter_paths(mixed_corpus))
    index, stats = build_parallel(paths, executor, workers, positions=True)
    assert as_bytes(index, tmp_path, executor) == as_bytes(reference, tmp_path, "ref")
    assert stats.workers == workers
    assert stats.merge_s >= 0 and stats.map_s >= 0
    if executor == "processes":
        assert stats.worker_pids and os.getpid() not in stats.worker_pids
        assert stats.worker_cpu_s > 0
    else:
        assert stats.worker_cpu_s == 0


@pytest.mark.parametrize(("executor", "workers"), CONFIGS)
def test_progress_sees_every_file(
    mixed_corpus: Path, executor: ExecutorName, workers: int
) -> None:
    paths = list(iter_paths(mixed_corpus))
    done: list[int] = []
    build_parallel(paths, executor, workers, progress=done.append)
    assert sum(done) == len(paths)


@pytest.mark.parametrize(("executor", "workers"), CONFIGS)
def test_a_failing_worker_fails_the_build_loudly(
    mixed_corpus: Path, executor: ExecutorName, workers: int
) -> None:
    paths = list(iter_paths(mixed_corpus))
    with pytest.raises(IndexBuildError, match="boom") as info:
        build_parallel(paths, executor, workers, worker=explode)
    assert isinstance(info.value.__cause__, ValueError)
    # the worker's own stack is part of the error, also from another process
    trace = "".join(traceback.format_exception(info.value))
    assert "explode" in trace and "boom" in trace


def test_unknown_executor() -> None:
    with pytest.raises(ValueError, match="unknown executor"):
        build_parallel([], "fibers")  # type: ignore[arg-type]


def test_zero_workers_means_one_per_cpu() -> None:
    assert resolve_workers(0) == (os.cpu_count() or 1)
    assert resolve_workers(3) == 3


def test_gil_check_is_a_bool() -> None:
    assert isinstance(gil_enabled(), bool)


# ---------------- the CLI ----------------


def test_cli_executors_write_identical_files(
    mixed_corpus: Path, tmp_path: Path
) -> None:
    files: list[bytes] = []
    for executor, workers in (("serial", "1"), ("threads", "2"), ("processes", "2")):
        out = tmp_path / f"{executor}.bin"
        result = runner.invoke(
            app,
            [
                "index",
                str(mixed_corpus),
                "--out",
                str(out),
                "--executor",
                executor,
                "--workers",
                workers,
            ],
        )
        assert result.exit_code == 0, result.output
        assert f"{executor}, {workers} workers" in result.stdout
        files.append(out.read_bytes())
    assert files[0] == files[1] == files[2]


def test_cli_shows_the_worker_traceback(
    mixed_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_build(*args: object, **kwargs: object) -> object:
        chunk = Chunk(0, 0, (Path("x.txt"),))
        try:
            explode(chunk)
        except ValueError as exc:
            raise IndexBuildError(chunk, exc) from exc
        raise AssertionError("unreachable")

    monkeypatch.setattr(cli, "build_parallel", broken_build)
    out = tmp_path / "never.bin"
    result = runner.invoke(app, ["index", str(mixed_corpus), "--out", str(out)])
    assert result.exit_code == 1
    assert "worker failed on chunk 0" in result.stderr
    assert "explode" in result.stderr  # the traceback, not just one line
    assert not out.exists()
