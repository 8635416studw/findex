"""Lab 08: the numbers for the README.

    python scripts/bench_lab08.py lab02 --before data/lab08/before
    python scripts/bench_lab08.py speed --before data/lab08/before
    python scripts/bench_lab08.py embed
    python scripts/bench_lab08.py modes
    python scripts/bench_lab08.py load --before data/lab08/before
    python scripts/bench_lab08.py deployed --url https://....onrender.com

`--before` is a git worktree of the tag lab-07. Old and new code are measured on
the same machine in the same minutes, taking turns, and not against numbers from
another day.

    lab02     the tables of lab 02, which were never filled in, with the old code
    speed     the M2 table (five queries), loading the index, building it
    embed     runs `findex embed`; then how much threads help with that work
    modes     precision@5 of the three modes on 15 queries, and what they cost
    load      the load test of lab 07 again, with the old and the new code
    deployed  the same against the public address

Every command adds its part to docs/lab08/results.json and does nothing if that
part is there already (--again measures it anew). add_lab08_readme.py puts all of
it into README.md and docs/lab-reports.md.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "lab08" / "results.json"
WORK = ROOT / "data" / "lab08"
INDEX = WORK / "index.bin"
PACKED = ROOT / "vectors" / "20news.npz"
ROUNDS = 5
MODE_IDS = ("keyword", "semantic", "hybrid")

Json = dict[str, Any]


def saved() -> Json:
    return json.loads(OUT.read_text(encoding="utf-8")) if OUT.is_file() else {}


def save(part: str, data: Json) -> None:
    results = saved()
    results[part] = data
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"saved {part} in {OUT.relative_to(ROOT)}", flush=True)


def spread(values: list[float]) -> Json:
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def machine() -> Json:
    from bench_lab05 import cpu_name, physical_cores, python_label

    return {
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "physical_cores": physical_cores(),
        "os": platform.platform(),
        "python": python_label(),
    }


def run_with(src: Path, args: list[str]) -> str:
    """Run a program with one of the two versions of findex, return its stdout."""
    from bench_lab07 import env

    done = subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env=env(INDEX, src=src),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(f"{args} failed:\n{done.stderr[-2000:]}")
    return done.stdout


# ---------------- lab02: the missing tables ----------------


def lab02(args: argparse.Namespace) -> None:
    """Run `findex.bench` with the lab 07 code: it still has the three index
    representations that lab 02 compared, and loads them as lab 02 did."""
    from bench_lab07 import env

    start, end = "<!-- BENCH:START -->", "<!-- BENCH:END -->"
    print("lab 02: building the index four times takes about 5 minutes", flush=True)
    program = [sys.executable, "-m", "findex.bench", "data/20news"]
    printed: list[str] = []
    with subprocess.Popen(
        program,
        cwd=ROOT,
        env=env(INDEX, src=args.before.resolve() / "src"),
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ) as running:
        assert running.stdout is not None
        tables = False
        for line in running.stdout:
            printed.append(line)
            tables = tables or start in line
            if not tables:
                print(line, end="", flush=True)  # its progress messages
    output = "".join(printed)
    if running.returncode != 0 or start not in output:
        raise RuntimeError("findex.bench did not finish")
    block = output.split(start, 1)[1].split(end, 1)[0].strip()
    save("lab02", {"markdown": block.splitlines()})


# ---------------- speed: lab 07 code against lab 08 code ----------------


def speed(args: argparse.Namespace) -> None:
    old, new = args.before.resolve() / "src", ROOT / "src"
    program = [str(ROOT / "scripts" / "searches_lab08.py"), str(INDEX)]
    times: dict[str, dict[str, list[float]]] = {"old": {}, "new": {}}
    loads: dict[str, list[float]] = {"old": [], "new": [], "mmap": []}
    queries: Json = {}
    for number in range(ROUNDS):
        print(f"searches, round {number + 1} of {ROUNDS} ...", flush=True)
        for name, src, extra in (
            ("old", old, []),
            ("new", new, []),
            ("mmap", new, ["--mmap"]),
        ):
            report: Json = json.loads(run_with(src, [*program, *extra]))
            loads[name].append(report["load_ms"])
            if name == "mmap":  # only for its load time
                continue
            for title, entry in report["queries"].items():
                queries[title] = {k: entry[k] for k in ("query", "matches")}
                ms = times[name].setdefault(title, [])
                ms.append(statistics.median(entry["ms"]))
    for title, entry in queries.items():
        entry["old_ms"] = spread(times["old"][title])
        entry["new_ms"] = spread(times["new"][title])
        entry["speedup"] = entry["old_ms"]["median"] / entry["new_ms"]["median"]
        print(
            f"  {entry['query']:24} {entry['old_ms']['median']:9.3f} ms -> "
            f"{entry['new_ms']['median']:7.3f} ms  ({entry['speedup']:.1f}x)"
        )

    builds: dict[str, list[float]] = {"old": [], "new": []}
    out = WORK / "built.bin"
    build = ["-m", "findex", "index", "data/20news", "--out", str(out), "--positions"]
    for number in range(3):
        print(f"findex index, round {number + 1} of 3 ...", flush=True)
        for name, src in (("old", old), ("new", new)):
            started = time.perf_counter()
            run_with(src, build)
            builds[name].append(time.perf_counter() - started)
    out.unlink(missing_ok=True)
    save(
        "speed",
        {
            "machine": machine(),
            "rounds": ROUNDS,
            "queries": queries,
            "load_ms": {name: spread(values) for name, values in loads.items()},
            "build_s": {name: spread(values) for name, values in builds.items()},
            "index_bytes": INDEX.stat().st_size,
        },
    )


# ---------------- embed ----------------


def embed(args: argparse.Namespace) -> None:
    import numpy as np

    from findex.semantic.build import default_threads
    from findex.semantic.chunks import cut_index
    from findex.semantic.model import Embedder, download
    from findex.semantic.vectors import files_of, has_vectors, load_vectors
    from findex.store import load

    folder = download()
    finished = "embed_run" in saved() and has_vectors(INDEX) and PACKED.is_file()
    if not finished:
        resumed = any(folder.glob("*.part"))  # then the time says nothing
        started = time.perf_counter()
        cmd = [sys.executable, "-m", "findex", "embed", str(INDEX)]
        # not captured: the progress bar belongs on the screen
        subprocess.run([*cmd, "--pack", str(PACKED)], cwd=ROOT, check=True)
        seconds = time.perf_counter() - started
        save("embed_run", {"seconds": None if resumed else seconds})

    index = load(INDEX)
    vectors = load_vectors(index, INDEX)
    embedder = Embedder(folder)
    chunks = cut_index(index, embedder.tokenizer)
    rng = np.random.default_rng(8)
    sample = [chunks[int(i)] for i in rng.choice(len(chunks), 300, replace=False)]
    cores = os.cpu_count() or 1
    scaling: Json = {}
    for threads in sorted({1, 2, 4, default_threads(), cores}):
        if threads > cores:
            continue
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(embedder.embed, sample[:32]))  # warm up
            started = time.perf_counter()
            list(pool.map(embedder.embed, sample))
            scaling[str(threads)] = len(sample) / (time.perf_counter() - started)
        print(f"  {threads:2} threads: {scaling[str(threads)]:6.1f} chunks/s")
    save(
        "embed",
        {
            "model": vectors.model,
            "chunks": len(vectors),
            "documents": vectors.num_docs,
            "pieces": len(chunks.pieces),
            "seconds": saved()["embed_run"]["seconds"],
            "threads": default_threads(),
            "chunks_per_second": scaling,
            "matrix_bytes": files_of(INDEX)[0].stat().st_size,
            "packed_bytes": PACKED.stat().st_size,
        },
    )


# ---------------- modes: quality and price ----------------


def modes(args: argparse.Namespace) -> None:
    from dataclasses import asdict

    from findex.evaluation import compare_modes, load_qrels, modes_table
    from findex.semantic.model import MODEL_ROOT
    from findex.semantic.modes import MODES, find, load_semantic
    from findex.store import load

    index = load(INDEX, mmap=True)
    semantic = load_semantic(index, INDEX, MODEL_ROOT)
    embedder, vectors = semantic.embedder, semantic.vectors
    qrels = load_qrels(ROOT / "qrels.json", paraphrases=True)
    rows = compare_modes(index, semantic, qrels)
    print("\n".join(modes_table(rows)))

    def fresh() -> None:
        index.matching.cache_clear()
        embedder.embed_query.cache_clear()

    def median_ms(work: Callable[[str], object], prepare: Callable[[], None]) -> float:
        times: list[float] = []
        for _ in range(5):
            for j in qrels:
                prepare()
                started = time.perf_counter()
                work(j.query)
                times.append((time.perf_counter() - started) * 1000)
        return statistics.median(times)

    cost = {
        mode: median_ms(lambda q, m=mode: find(index, q, m, None, 10, semantic), fresh)
        for mode in MODES
    }
    cost["embed_question"] = median_ms(embedder.embed_text, lambda: None)
    question = embedder.embed_text(qrels[0].query)
    cost["matrix_product"] = median_ms(
        lambda _: vectors.matrix @ question, lambda: None
    )
    for name, ms in cost.items():
        print(f"  {name:16} {ms:6.2f} ms")
    save("modes", {"rows": [asdict(r) for r in rows], "ms": cost})


# ---------------- load: the test of lab 07 again ----------------


def page_parts() -> Json:
    """Where the time of one answer goes, without any HTTP: the search, reading the
    ten posts from the disk, finding the snippets in them."""
    from findex.semantic.modes import find
    from findex.snippets import read_document
    from findex.store import load as load_index
    from findex.web.service import best_snippet, query_terms

    query = "space shuttle"  # the one in the load test
    index, terms = load_index(INDEX, mmap=True), query_terms(query)
    laps: dict[str, list[float]] = {"search": [], "files": [], "snippets": []}
    for _ in range(50):
        started = time.perf_counter()
        _, hits = find(index, query)
        found = time.perf_counter()
        texts = [read_document(index.doc_meta[hit.doc_id].path) for hit in hits]
        read = time.perf_counter()
        for text in texts:
            best_snippet(text, terms)
        done = time.perf_counter()
        laps["search"].append((found - started) * 1000)
        laps["files"].append((read - found) * 1000)
        laps["snippets"].append((done - read) * 1000)
    return {name: statistics.median(values) for name, values in laps.items()}


def load(args: argparse.Namespace) -> None:
    import bench_lab07
    import httpx
    from bench_lab07 import SEARCH, checked_oha, load_test, oha_version, server

    bench_lab07.WORK.mkdir(parents=True, exist_ok=True)  # server logs, oha
    old, new = args.before.resolve() / "src", ROOT / "src"
    results: Json = {}
    oha: str | None = None
    version: str | None = None
    for workers in (1, args.workers):
        for name, src in (("old", old), ("new", new)):
            print(f"{name} code, {workers} worker(s): load test ...", flush=True)
            with server("def", workers, INDEX, src) as base:
                if not results:
                    oha = checked_oha(base)
                    version = oha_version(oha) if oha else None
                one = [
                    httpx.get(base + SEARCH, timeout=60).json()["took_ms"]
                    for _ in range(20)
                ]
                result = load_test(oha, base + SEARCH, args.seconds, args.clients, True)
                result["one_search_ms"] = statistics.median(one)
                result["workers"] = workers
                results[f"{name}-{workers}"] = result
    parts = page_parts()
    print("  one answer without HTTP:", {k: round(v, 2) for k, v in parts.items()})
    save(
        "load",
        {"oha": version, "clients": args.clients, "runs": results, "parts_ms": parts},
    )


def deployed(args: argparse.Namespace) -> None:
    """The public service, as in lab 07: 20 clients for 30 seconds."""
    import bench_lab07
    import httpx
    from bench_lab07 import SEARCH, checked_oha, load_test

    bench_lab07.WORK.mkdir(parents=True, exist_ok=True)
    base = args.url.rstrip("/")

    def median_took(client: httpx.Client, url: str) -> float:
        times = [client.get(base + url).json()["took_ms"] for _ in range(7)]
        return statistics.median(times)

    with httpx.Client(timeout=180) as client:
        client.get(f"{base}/health").raise_for_status()  # wakes a sleeping service
        stats = client.get(f"{base}/stats").json()
        took = {mode: median_took(client, f"{SEARCH}&mode={mode}") for mode in MODE_IDS}
    print(f"load test of {base} ...", flush=True)
    oha = checked_oha(base)
    result = load_test(oha, base + SEARCH, args.seconds, args.clients, False)
    save("deployed", {"url": base, "stats": stats, "took_ms": took, "load": result})


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 08 measurements")
    parser.add_argument("--again", action="store_true", help="also if it is saved")
    sub = parser.add_subparsers(dest="command", required=True)
    commands = {"lab02": lab02, "speed": speed, "embed": embed, "modes": modes}
    for name, run in commands.items():
        command = sub.add_parser(name)
        command.set_defaults(run=run)
        if name in ("lab02", "speed"):
            command.add_argument("--before", type=Path, required=True)
    command = sub.add_parser("load")
    command.set_defaults(run=load)
    command.add_argument("--before", type=Path, required=True)
    command.add_argument("--seconds", type=int, default=15)
    command.add_argument("--clients", type=int, default=50)
    command.add_argument("--workers", type=int, default=4)
    command = sub.add_parser("deployed")
    command.set_defaults(run=deployed)
    command.add_argument("--url", required=True)
    command.add_argument("--seconds", type=int, default=30)
    command.add_argument("--clients", type=int, default=20)
    args = parser.parse_args()
    if args.command in saved() and not args.again:
        print(f"{args.command}: already measured")
        return
    if not INDEX.is_file():
        sys.exit(f"index not found: {INDEX}")
    args.run(args)


if __name__ == "__main__":
    main()
