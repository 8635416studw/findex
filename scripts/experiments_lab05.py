"""Lab 05 "prove it" experiments: threads vs processes vs the GIL.

    uv run python scripts/experiments_lab05.py --out docs/lab05/experiments-gil.json

Run it under the normal build and under the free-threaded 3.13t build; the
benchmark script does both. Only the standard library is used, so it runs on
any interpreter without installing anything.

1. CPU-bound work: one call, two calls in a row, two threads, two processes.
2. Lost updates: threads doing `counter += 1` (and Counter[word] += 1) on
   shared state, with and without a Lock.
3. The switch interval: how often the GIL is handed between threads.
4. Sending a lambda to a process pool (it cannot be pickled).
5. dis: the bytecode of `counter += 1`, where a thread switch loses updates.
"""

from __future__ import annotations

import argparse
import dis
import io
import json
import multiprocessing
import platform
import sys
import sysconfig
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

CRUNCH_N = 8_000_000


def crunch(n: int = CRUNCH_N) -> int:
    """Pure-Python CPU work: holds the GIL the whole time."""
    total = 0
    for i in range(n):
        total += i * i % 7
    return total


def timed(fn: Callable[[], object]) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def gil_enabled() -> bool:
    check: Any = getattr(sys, "_is_gil_enabled", None)
    return True if check is None else bool(check())


def python_label() -> str:
    v = sys.version_info
    ft = "t" if sysconfig.get_config_var("Py_GIL_DISABLED") else ""
    return f"{v.major}.{v.minor}.{v.micro}{ft}"


# ---------------- 1. CPU-bound scaling ----------------


def cpu_scaling() -> dict[str, float]:
    crunch(200_000)  # warm-up
    single = timed(crunch)
    serial = timed(lambda: (crunch(), crunch()))

    def two_threads() -> None:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(crunch, [CRUNCH_N, CRUNCH_N]))

    def two_processes() -> None:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(2, mp_context=ctx) as pool:
            list(pool.map(crunch, [CRUNCH_N, CRUNCH_N]))

    return {
        "single_s": single,
        "serial_2_s": serial,
        "threads_2_s": timed(two_threads),
        "processes_2_s": timed(two_processes),  # includes starting 2 processes
    }


# ---------------- 2. lost updates ----------------

counter = 0


def _bump(n: int) -> None:
    global counter
    for _ in range(n):
        counter += 1


def _noop() -> None:
    pass


def _bump_with_call(n: int) -> None:
    """Read, call a function, write: the call is a place to switch threads."""
    global counter
    for _ in range(n):
        value = counter
        _noop()
        counter = value + 1


def _bump_with_call_locked(n: int, lock: threading.Lock) -> None:
    global counter
    for _ in range(n):
        with lock:
            value = counter
            _noop()
            counter = value + 1


def _bump_locked(n: int, lock: threading.Lock) -> None:
    global counter
    for _ in range(n):
        with lock:
            counter += 1


def _bump_counter(c: Counter[str], n: int) -> None:
    for _ in range(n):
        c["shuttle"] += 1


def _bump_counter_locked(c: Counter[str], n: int, lock: threading.Lock) -> None:
    for _ in range(n):
        with lock:
            c["shuttle"] += 1


def _run_threads(targets: list[Callable[[], None]]) -> float:
    threads = [threading.Thread(target=t) for t in targets]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return time.perf_counter() - t0


def races(threads: int = 4, n: int = 250_000, repeats: int = 3) -> dict[str, Any]:
    """Each case runs `repeats` times; we report the worst loss seen."""
    global counter
    expected = threads * n
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # switch threads as often as possible
    out: dict[str, Any] = {"threads": threads, "per_thread": n, "expected": expected}
    try:

        def plain() -> tuple[int, float]:
            global counter
            counter = 0
            s = _run_threads([lambda: _bump(n)] * threads)
            return counter, s

        def locked() -> tuple[int, float]:
            global counter
            counter = 0
            lock = threading.Lock()
            s = _run_threads([lambda: _bump_locked(n, lock)] * threads)
            return counter, s

        def with_call() -> tuple[int, float]:
            global counter
            counter = 0
            s = _run_threads([lambda: _bump_with_call(n)] * threads)
            return counter, s

        def with_call_locked() -> tuple[int, float]:
            global counter
            counter = 0
            lock = threading.Lock()
            s = _run_threads([lambda: _bump_with_call_locked(n, lock)] * threads)
            return counter, s

        def shared_counter() -> tuple[int, float]:
            c: Counter[str] = Counter()
            s = _run_threads([lambda: _bump_counter(c, n)] * threads)
            return c["shuttle"], s

        def shared_counter_locked() -> tuple[int, float]:
            c: Counter[str] = Counter()
            lock = threading.Lock()
            s = _run_threads([lambda: _bump_counter_locked(c, n, lock)] * threads)
            return c["shuttle"], s

        cases: dict[str, Callable[[], tuple[int, float]]] = {
            "int += 1": plain,
            "int += 1 with Lock": locked,
            "read, call, write": with_call,
            "read, call, write with Lock": with_call_locked,
            "Counter[w] += 1": shared_counter,
            "Counter[w] += 1 with Lock": shared_counter_locked,
        }
        for name, case in cases.items():
            worst, seconds = expected, 0.0
            for _ in range(repeats):
                got, s = case()
                worst = min(worst, got)
                seconds = max(seconds, s)
            out[name] = {"got": worst, "lost": expected - worst, "seconds": seconds}
    finally:
        sys.setswitchinterval(old)
    return out


# ---------------- 3. switch interval ----------------


def switch_interval() -> dict[str, float]:
    old = sys.getswitchinterval()
    out: dict[str, float] = {"default_interval_s": old}
    try:
        for interval in (0.1, old, 0.0001, 1e-6):
            sys.setswitchinterval(interval)
            with ThreadPoolExecutor(2) as pool:
                t0 = time.perf_counter()
                list(pool.map(crunch, [CRUNCH_N, CRUNCH_N]))
                out[f"{interval:g}"] = time.perf_counter() - t0
    finally:
        sys.setswitchinterval(old)
    return out


# ---------------- 4. a lambda cannot cross to a process ----------------


def lambda_to_process() -> dict[str, str]:
    ctx = multiprocessing.get_context("spawn")
    try:
        with ProcessPoolExecutor(1, mp_context=ctx) as pool:
            pool.submit(lambda: 42).result()
    except Exception as exc:
        return {"error": type(exc).__name__, "message": str(exc)[:300]}
    return {"error": "none", "message": "the lambda was accepted (unexpected)"}


# ---------------- 5. dis ----------------


def increment() -> None:
    global counter
    counter += 1


def bytecode() -> str:
    buffer = io.StringIO()
    dis.dis(increment, file=buffer)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    print(f"python {python_label()}, GIL enabled: {gil_enabled()}", flush=True)
    result: dict[str, Any] = {
        "python": python_label(),
        "gil_enabled": gil_enabled(),
        "platform": platform.platform(),
    }
    steps: list[tuple[str, Callable[[], Any]]] = [
        ("cpu", cpu_scaling),
        ("races", races),
        ("switch_interval", switch_interval),
        ("lambda", lambda_to_process),
        ("dis", bytecode),
    ]
    for name, step in steps:
        print(f"  experiment: {name} ...", flush=True)
        result[name] = step()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    cpu = result["cpu"]
    print(
        f"  single {cpu['single_s']:.2f}s | 2 serial {cpu['serial_2_s']:.2f}s | "
        f"2 threads {cpu['threads_2_s']:.2f}s | 2 processes {cpu['processes_2_s']:.2f}s"
    )
    for case in ("int += 1", "read, call, write", "Counter[w] += 1"):
        print(f"  race {case}: lost {result['races'][case]['lost']:,} updates")
    print(f"  saved {args.out}")


if __name__ == "__main__":
    main()
