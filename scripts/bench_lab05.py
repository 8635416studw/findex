"""Lab 05, M3 + M4: benchmark the parallel index build.

    uv run python scripts/bench_lab05.py run --corpus data/20news --runs 3

What `run` does (results are saved after every single measurement, so if
it is stopped you just start it again and it continues where it stopped):

  1. the "prove it" experiments (scripts/experiments_lab05.py), normal build
  2. one warm-up build (fills the OS file cache, not recorded)
  3. every configuration, each measured --runs times in a FRESH process:
        serial x1, threads x{1,2,4,8,cpus}, processes x{1,2,4,8,cpus}
     A fresh process per measurement keeps the "peak RSS" honest: the peak
     is per process and would otherwise only ever grow.
  4. an I/O-bound counter-benchmark: reading every corpus file with threads
  5. free-threaded Python 3.13t (installed with `uv python install 3.13t`):
     the experiments again, then serial x1 and threads x{1,2,4,8,cpus}

Output: docs/lab05/results.json and docs/lab05/experiments-*.json.
Plot:   scripts/plot_lab05.py.  README section: scripts/add_lab05_readme.py.

`child` measures ONE build and prints one JSON line; `run` starts it with
the right interpreter. Only the standard library is used here, so the same
file runs under 3.13t with just `src/` on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "lab05"
RESULTS = OUT_DIR / "results.json"
FT_VERSION = "3.13t"
RUN_TIMEOUT_S = 1800


# ---------------- small helpers (stdlib only) ----------------


def python_label() -> str:
    v = sys.version_info
    ft = "t" if sysconfig.get_config_var("Py_GIL_DISABLED") else ""
    return f"{v.major}.{v.minor}.{v.micro}{ft}"


def peak_rss_bytes() -> int:
    """Peak resident memory of THIS process (0 if it cannot be read)."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            get_info = kernel32.K32GetProcessMemoryInfo
            get_info.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(Counters),
                wintypes.DWORD,
            ]
            get_info.restype = wintypes.BOOL
            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            ok = get_info(
                kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            )
            return int(counters.PeakWorkingSetSize) if ok else 0
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak) if sys.platform == "darwin" else int(peak) * 1024
    except Exception:
        return 0


def cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return out.stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def physical_cores() -> int | None:
    try:
        if sys.platform == "win32":
            out = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | "
                    "Measure-Object -Property NumberOfCores -Sum).Sum",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            return int(out.stdout.strip())
        if sys.platform.startswith("linux"):
            cores: set[tuple[str, str]] = set()
            phys = core = ""
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("physical id"):
                    phys = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":", 1)[1].strip()
                    cores.add((phys, core))
            return len(cores) or None
    except Exception:
        pass
    return None


def worker_counts() -> list[int]:
    return sorted({1, 2, 4, 8, os.cpu_count() or 1})


def corpus_paths(corpus: Path, limit: int) -> list[Path]:
    from findex.corpus import iter_paths

    paths = list(iter_paths(corpus))
    return paths[:limit] if limit else paths


# ---------------- child: one measured build ----------------


def child(args: argparse.Namespace) -> None:
    from findex.parallel import build_parallel, gil_enabled
    from findex.store import save

    paths = corpus_paths(Path(args.corpus), args.limit)
    gc.collect()
    cpu0 = time.process_time()
    t0 = time.perf_counter()
    index, stats = build_parallel(paths, args.executor, args.workers)
    wall = time.perf_counter() - t0
    # process_time() counts every thread of THIS process; worker processes
    # report their own CPU (start-up and imports included)
    cpu = time.process_time() - cpu0 + stats.worker_cpu_s
    result: dict[str, Any] = {
        "executor": args.executor,
        "workers": stats.workers,
        "wall_s": wall,
        "cpu_s": cpu,
        "map_s": stats.map_s,
        "merge_s": stats.merge_s,
        "peak_rss": peak_rss_bytes(),
        "chunks": stats.chunks,
        "docs": index.num_docs,
        "terms": len(index),
        "gil_enabled": gil_enabled(),
        "python": python_label(),
    }
    if args.digest:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.bin"
            save(index, path)
            result["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    print("RESULT " + json.dumps(result), flush=True)


# ---------------- run: everything ----------------


def load_results(corpus: str, limit: int, runs: int) -> dict[str, Any]:
    if RESULTS.exists():
        data: dict[str, Any] = json.loads(RESULTS.read_text(encoding="utf-8"))
        same = (
            data.get("corpus", {}).get("path") == corpus
            and data.get("corpus", {}).get("limit") == limit
        )
        if same:
            data["runs_per_config"] = runs
            return data
        print("results.json is for another corpus: starting over")
    return {
        "corpus": {"path": corpus, "limit": limit},
        "runs_per_config": runs,
        "configs": {},
    }


def save_results(data: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = RESULTS.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(RESULTS)


def child_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env.pop("VIRTUAL_ENV", None)
    env.pop("PYTHON_GIL", None)  # PYTHON_GIL=1 would switch the GIL back on
    env["PYTHONUTF8"] = "1"
    return env


def run_child(
    python: str, executor: str, workers: int, corpus: str, limit: int, digest: bool
) -> dict[str, Any]:
    cmd = [
        python,
        str(Path(__file__).resolve()),
        "child",
        "--corpus",
        corpus,
        "--executor",
        executor,
        "--workers",
        str(workers),
        "--limit",
        str(limit),
    ]
    if digest:
        cmd.append("--digest")
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=child_env(),
        timeout=RUN_TIMEOUT_S,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    raise RuntimeError(
        f"benchmark run failed ({' '.join(cmd)}), exit code {proc.returncode}:\n"
        f"{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
    )


def find_free_threaded() -> str | None:
    """Path of a free-threaded 3.13t interpreter; installs it with uv if needed."""
    for attempt in range(2):
        try:
            found = subprocess.run(
                ["uv", "python", "find", FT_VERSION],
                capture_output=True,
                text=True,
                timeout=120,
                env=child_env(),
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        path = found.stdout.strip().splitlines()[-1] if found.stdout.strip() else ""
        if found.returncode == 0 and path:
            check = subprocess.run(
                [
                    path,
                    "-c",
                    "import sysconfig; "
                    "print(sysconfig.get_config_var('Py_GIL_DISABLED'))",
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if check.stdout.strip() == "1":
                return path
        if attempt == 0:
            print(
                f"installing free-threaded Python {FT_VERSION} with uv ...", flush=True
            )
            subprocess.run(["uv", "python", "install", FT_VERSION], timeout=900)
    return None


def run_experiments(python: str, name: str) -> None:
    out = OUT_DIR / f"experiments-{name}.json"
    if out.exists():
        print(f"experiments ({name}): already done")
        return
    print(f"experiments ({name}) ...", flush=True)
    subprocess.run(
        [python, str(ROOT / "scripts" / "experiments_lab05.py"), "--out", str(out)],
        check=True,
        env=child_env(),
        timeout=RUN_TIMEOUT_S,
    )


def io_benchmark(paths: list[Path], runs: int) -> dict[str, Any]:
    """Read every file (bytes only, no parsing) with 1..N threads."""

    def read_all(workers: int) -> float:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(workers) as pool:
            for _ in pool.map(Path.read_bytes, paths, chunksize=64):
                pass
        return time.perf_counter() - t0

    read_all(8)  # warm-up
    result: dict[str, Any] = {"files": len(paths), "runs": {}}
    for workers in worker_counts():
        times = [read_all(workers) for _ in range(runs)]
        result["runs"][str(workers)] = times
        print(f"  io threads x{workers}: {statistics.median(times):.2f} s", flush=True)
    return result


def measure(
    data: dict[str, Any],
    build: str,
    python: str,
    executor: str,
    workers: int,
    args: argparse.Namespace,
) -> None:
    key = f"{build}:{executor}:{workers}"
    entry = data["configs"].setdefault(
        key, {"build": build, "executor": executor, "workers": workers, "runs": []}
    )
    runs: list[dict[str, Any]] = entry["runs"]
    while len(runs) < args.runs:
        result = run_child(
            python, executor, workers, args.corpus, args.limit, digest=not runs
        )
        runs.append(result)
        save_results(data)
        print(
            f"  {build:>3} {executor:>9} x{workers:<2} run {len(runs)}/{args.runs}: "
            f"wall {result['wall_s']:6.2f} s  cpu {result['cpu_s']:6.2f} s  "
            f"merge {result['merge_s']:5.2f} s  "
            f"rss {result['peak_rss'] / 2**20:6.0f} MiB",
            flush=True,
        )


def run(args: argparse.Namespace) -> None:
    corpus = Path(args.corpus)
    if not corpus.exists():
        sys.exit(f"corpus not found: {corpus} (see README: download the corpus)")
    data = load_results(args.corpus, args.limit, args.runs)
    data["machine"] = {
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "physical_cores": physical_cores(),
        "os": platform.platform(),
        "python": python_label(),
    }
    paths = corpus_paths(corpus, args.limit)
    data["corpus"]["files"] = len(paths)
    save_results(data)
    counts = worker_counts()
    print(
        f"CPU: {data['machine']['cpu']}, {os.cpu_count()} logical CPUs; "
        f"{len(paths):,} files; workers {counts}; {args.runs} runs each",
        flush=True,
    )

    run_experiments(sys.executable, "gil")

    configs = [("serial", 1)]
    configs += [("threads", w) for w in counts]
    configs += [("processes", w) for w in counts]
    todo = [
        c
        for c in configs
        if len(data["configs"].get(f"gil:{c[0]}:{c[1]}", {}).get("runs", []))
        < args.runs
    ]
    if todo:
        print("warm-up build (not recorded) ...", flush=True)
        run_child(sys.executable, "serial", 1, args.corpus, args.limit, digest=False)
    for executor, workers in configs:
        measure(data, "gil", sys.executable, executor, workers, args)

    if "io" not in data:
        print("I/O counter-benchmark (threads reading files) ...", flush=True)
        data["io"] = io_benchmark(paths, args.runs)
        save_results(data)

    if args.skip_ft:
        print("free-threaded build skipped (--skip-ft)")
        return
    ft = args.ft_python or find_free_threaded()
    if ft is None:
        data["ft_error"] = f"could not install or find Python {FT_VERSION}"
        save_results(data)
        print(f"WARNING: {data['ft_error']}; continuing without it")
        return
    data.pop("ft_error", None)
    print(f"free-threaded interpreter: {ft}", flush=True)
    try:
        run_experiments(ft, "ft")
        for executor, workers in [("serial", 1)] + [("threads", w) for w in counts]:
            measure(data, "ft", ft, executor, workers, args)
    except (RuntimeError, subprocess.SubprocessError) as exc:
        data["ft_error"] = str(exc)[-1500:]
        save_results(data)
        print(f"WARNING: free-threaded runs failed: {exc}")
        return
    print(f"done: {RESULTS}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 05 benchmark")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run every experiment and benchmark")
    p_run.add_argument("--corpus", default="data/20news")
    p_run.add_argument("--runs", type=int, default=3)
    p_run.add_argument("--limit", type=int, default=0, help="first N files (0 = all)")
    p_run.add_argument("--skip-ft", action="store_true", help="no 3.13t runs")
    p_run.add_argument("--ft-python", help="path of a 3.13t python (default: uv)")

    p_child = sub.add_parser("child", help="measure one build (used by run)")
    p_child.add_argument("--corpus", required=True)
    p_child.add_argument("--executor", required=True)
    p_child.add_argument("--workers", type=int, required=True)
    p_child.add_argument("--limit", type=int, default=0)
    p_child.add_argument("--digest", action="store_true")

    args = parser.parse_args()
    if args.command == "child":
        child(args)
    else:
        run(args)


# the guard is required: "spawn" workers import this file again
if __name__ == "__main__":
    main()
