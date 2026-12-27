"""Lab 07: measure the web service.

    uv run python scripts/bench_lab07.py local --index data/lab07/index.bin
    uv run python scripts/bench_lab07.py deployed --url https://....onrender.com

`local` starts real servers on this machine and writes docs/lab07/results.json:

  M2  20 searches at the same moment, with /search as `async def`, as `def` in
      FastAPI's default pool of 40 threads, and as `def` in this project's pool
      of 2. While they run, /health is asked again and again: does the server
      still answer?
  M4  load tests with oha, 50 clients: 1 worker `async def`, 1 worker `def`,
      4 workers. Every request opens a new connection, like a new visitor. With
      permanent connections the worker that wakes up first can accept nearly all
      50 of them, the others stay idle, and the 4-worker row becomes a lottery.

`deployed` runs oha with 20 connections against the public address and writes
docs/lab07/deployed.json.

oha is looked for on PATH; if it is missing, the official release file is
downloaded into data/lab07/ (not committed). If it cannot run here at all, a
small Python load generator takes its place and the results say so.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import platform
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
from bench_lab05 import cpu_name, physical_cores, python_label

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "lab07"
WORK = ROOT / "data" / "lab07"
WINDOWS = sys.platform == "win32"

QUERY = "space shuttle"
SEARCH = "/search?q=space+shuttle"
BURST = 20  # searches at the same moment (M2)
READY_LINE = "Application startup complete"
OHA_RELEASES = "https://github.com/hatoo/oha/releases/latest/download/"

# name -> (kind of route, size of the thread pool; None = the project's setting)
VARIANTS: dict[str, tuple[str, int | None]] = {
    "async def": ("async def", None),
    "def, 40 threads": ("def", 40),
    "def": ("def", None),
}

Json = dict[str, Any]


# ---------------- servers ----------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def env(
    index: Path, threads: int | None = None, src: Path = ROOT / "src"
) -> dict[str, str]:
    e = dict(os.environ)
    extra = os.environ.get("PYTHONPATH", "")
    e["PYTHONPATH"] = os.pathsep.join(p for p in (str(src), extra) if p)
    e["PYTHONUTF8"] = "1"
    e["INDEX_PATH"] = str(index)
    e["LOG_LEVEL"] = "INFO"  # one log line per request, as in production
    e.pop("THREADS", None)
    if threads is not None:
        e["THREADS"] = str(threads)
    return e


def stop(proc: subprocess.Popen[bytes]) -> None:
    """Stop a server together with its worker processes."""
    if WINDOWS:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=20)
        return
    proc.kill()


@contextlib.contextmanager
def server(
    variant: str, workers: int, index: Path, src: Path = ROOT / "src"
) -> Iterator[str]:
    """Run one variant of the service, yield its address when it is ready.

    `src` lets lab 08 start the code of an earlier lab the same way.
    """
    port = free_port()
    kind, threads = VARIANTS[variant]
    if kind == "def":  # exactly what a user would start
        cmd = [sys.executable, "-m", "findex", "serve"]
        cmd += ["--port", str(port), "--workers", str(workers)]
    else:
        cmd = [sys.executable, str(ROOT / "scripts" / "async_variant.py")]
        cmd += ["--port", str(port)]
    log_path = WORK / f"server-{list(VARIANTS).index(variant)}-{workers}.log"
    base = f"http://127.0.0.1:{port}"
    with log_path.open("wb") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env(index, threads, src),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=not WINDOWS,
        )
        try:
            wait_ready(proc, log_path, base, workers)
            yield base
        finally:
            stop(proc)


def wait_ready(
    proc: subprocess.Popen[bytes], log_path: Path, base: str, workers: int
) -> None:
    """Every worker loads its own copy of the index: wait for all of them.

    They say so in the log. If their lines do not reach the file (that depends
    on how the system passes stdout on), 15 s after the first good /health is
    long enough for the others too.
    """
    deadline = time.monotonic() + 180
    first_ok: float | None = None
    while time.monotonic() < deadline:
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if proc.poll() is not None:
            raise RuntimeError(f"the server stopped:\n{text[-3000:]}")
        with contextlib.suppress(httpx.HTTPError):
            if httpx.get(f"{base}/health", timeout=10).status_code == 200:
                first_ok = first_ok or time.monotonic()
                if text.count(READY_LINE) >= workers:
                    return
        if first_ok is not None and time.monotonic() - first_ok > 15:
            return
        time.sleep(0.2)
    raise RuntimeError(f"the server was not ready in time, see {log_path}")


# ---------------- M2: 20 searches at the same moment ----------------


async def burst(base: str) -> Json:
    """20 concurrent searches, and what /health felt like meanwhile."""
    searches: list[float] = []
    health: list[float] = []

    async def timed_get(client: httpx.AsyncClient, url: str, out: list[float]) -> None:
        started = time.perf_counter()
        response = await client.get(url)
        response.raise_for_status()
        out.append(time.perf_counter() - started)

    async with (
        httpx.AsyncClient(base_url=base, timeout=120) as client,
        httpx.AsyncClient(base_url=base, timeout=120) as probe,
    ):
        await client.get(SEARCH)  # warm up, not counted
        await probe.get("/health")

        async def keep_asking() -> None:
            while True:
                await timed_get(probe, "/health", health)

        asking = asyncio.create_task(keep_asking())
        started = time.perf_counter()
        async with asyncio.TaskGroup() as group:
            for _ in range(BURST):
                group.create_task(timed_get(client, SEARCH, searches))
        wall = time.perf_counter() - started
        # the last question may still wait for its answer: let it finish
        asked = len(health)
        deadline = time.perf_counter() + 5
        while len(health) == asked and time.perf_counter() < deadline:
            await asyncio.sleep(0.001)
        asking.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asking
    return {
        "wall_s": wall,
        "search_median_s": statistics.median(searches),
        "search_max_s": max(searches),
        "health_median_s": statistics.median(health),
        "health_max_s": max(health),
        "health_answers": len(health),
    }


# ---------------- oha ----------------


def oha_version(path: Path | str) -> str | None:
    """'1.16.0', or None if this file cannot be started here."""
    try:
        done = subprocess.run(
            [str(path), "--version"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.split()[-1] if done.returncode == 0 and done.stdout else None


works = oha_version  # None is false: "does it run at all?"


def find_oha() -> str | None:
    """oha from PATH, from an earlier download, or from its GitHub releases."""
    on_path = shutil.which("oha")
    if on_path and works(on_path):
        return on_path
    names = {"win32": "oha-windows-amd64.exe", "linux": "oha-linux-amd64"}
    name = names.get(sys.platform)
    if name is None or os.environ.get("FINDEX_NO_DOWNLOAD"):
        return None
    local = WORK / name
    if local.exists() and works(local):
        return str(local)
    print(f"downloading {OHA_RELEASES}{name} ...", flush=True)
    try:
        partial = local.with_suffix(".part")
        with urllib.request.urlopen(OHA_RELEASES + name, timeout=60) as response:
            partial.write_bytes(response.read())
        partial.replace(local)
        local.chmod(0o755)
    except OSError as exc:
        print(f"  download failed: {exc}", flush=True)
    if local.exists() and works(local):
        return str(local)
    if WINDOWS and shutil.which("winget"):
        print("trying winget install hatoo.oha ...", flush=True)
        agree = ["--accept-package-agreements", "--accept-source-agreements"]
        subprocess.run(
            ["winget", "install", "--id", "hatoo.oha", "-e", "--silent", *agree],
            check=False,
            timeout=300,
        )
        links = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/WinGet/Links"
        for candidate in (links / "oha.exe", shutil.which("oha")):
            if candidate and works(candidate):
                return str(candidate)
    return None


def checked_oha(base: str) -> str | None:
    """find_oha(), but only if it can really measure this service."""
    oha = find_oha()
    if oha is not None:
        try:
            with_oha(oha, f"{base}/health", 1, 1, True)
            return oha
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            print(f"  {exc}", flush=True)
        except subprocess.TimeoutExpired:
            print("  oha did not finish", flush=True)
    print("WARNING: oha does not work here, using the Python load generator")
    return None


def with_oha(oha: str, url: str, seconds: int, clients: int, fresh: bool) -> Json:
    cmd = [oha, "--no-tui", "--output-format", "json"]
    cmd += ["-z", f"{seconds}s", "-c", str(clients)]
    cmd += ["--disable-keepalive", url] if fresh else [url]
    done = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=seconds + 300,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(f"oha failed:\n{done.stdout[-500:]}\n{done.stderr[-2000:]}")
    report: Json = json.loads(done.stdout)
    percentiles: dict[str, float] = report["latencyPercentiles"]
    statuses: dict[str, int] = report["statusCodeDistribution"]
    return {
        "tool": "oha",
        "requests": sum(statuses.values()),
        "not_200": sum(n for code, n in statuses.items() if code != "200"),
        "rps": report["summary"]["requestsPerSec"],
        "p50_ms": percentiles["p50"] * 1000,
        "p95_ms": percentiles["p95"] * 1000,
        "p99_ms": percentiles["p99"] * 1000,
    }


async def _python_load(url: str, seconds: float, clients: int, fresh: bool) -> Json:
    """The same closed loop as oha: every client asks, waits, asks again."""
    latencies: list[float] = []
    not_200 = 0
    limits = httpx.Limits(max_connections=clients)
    headers = {"Connection": "close"} if fresh else {}
    async with httpx.AsyncClient(timeout=120, limits=limits, headers=headers) as client:
        started = time.perf_counter()

        async def one_client() -> None:
            nonlocal not_200
            while time.perf_counter() - started < seconds:
                t = time.perf_counter()
                response = await client.get(url)
                latencies.append(time.perf_counter() - t)
                not_200 += response.status_code != 200

        async with asyncio.TaskGroup() as group:
            for _ in range(clients):
                group.create_task(one_client())
        wall = time.perf_counter() - started
    latencies.sort()

    def percentile(p: float) -> float:
        return latencies[min(len(latencies) - 1, int(len(latencies) * p))] * 1000

    return {
        "tool": "python",
        "requests": len(latencies),
        "not_200": not_200,
        "rps": len(latencies) / wall,
        "p50_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
    }


def load_test(
    oha: str | None, url: str, seconds: int, clients: int, fresh: bool
) -> Json:
    """Warm up for a moment, then measure."""
    for duration in (3, seconds):
        if oha is None:
            result = asyncio.run(_python_load(url, duration, clients, fresh))
        else:
            result = with_oha(oha, url, duration, clients, fresh)
    result["seconds"] = seconds
    result["clients"] = clients
    result["fresh_connections"] = fresh
    print(
        f"  {result['rps']:.1f} requests/s, p50 {result['p50_ms']:.0f} ms, "
        f"p95 {result['p95_ms']:.0f} ms, p99 {result['p99_ms']:.0f} ms "
        f"({result['requests']} requests, {result['not_200']} not 200)",
        flush=True,
    )
    return result


# ---------------- commands ----------------


def write(name: str, data: Json) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"saved {path.relative_to(ROOT)}", flush=True)


def run_local(args: argparse.Namespace) -> None:
    index = Path(args.index).resolve()
    if not index.is_file():
        sys.exit(f"index not found: {index}")
    WORK.mkdir(parents=True, exist_ok=True)
    results: Json = {
        "machine": {
            "cpu": cpu_name(),
            "logical_cpus": os.cpu_count(),
            "physical_cores": physical_cores(),
            "os": platform.platform(),
            "python": python_label(),
        },
        "query": QUERY,
        "burst": {"requests": BURST, "rounds": args.rounds},
        "load": {},
    }
    oha: str | None = None
    for variant in VARIANTS:
        print(f"1 worker, {variant}: {BURST} searches at once ...", flush=True)
        with server(variant, 1, index) as base:
            if "index" not in results:
                oha = checked_oha(base)
                results["oha"] = oha_version(oha) if oha else None
                results["index"] = httpx.get(f"{base}/stats", timeout=60).json()
                one = [
                    httpx.get(base + SEARCH, timeout=60).json()["took_ms"]
                    for _ in range(20)
                ]
                results["one_search_ms"] = statistics.median(one)
            rounds = [asyncio.run(burst(base)) for _ in range(args.rounds)]
            medians = {
                key: statistics.median(r[key] for r in rounds) for key in rounds[0]
            }
            results["burst"][variant] = medians
            print(
                f"  all done in {medians['wall_s'] * 1000:.0f} ms; /health meanwhile: "
                f"median {medians['health_median_s'] * 1000:.0f} ms, "
                f"slowest {medians['health_max_s'] * 1000:.0f} ms",
                flush=True,
            )
            if variant == "def, 40 threads":
                continue  # not a row of the load test table
            print(f"1 worker, {variant}: load test ...", flush=True)
            results["load"][variant] = load_test(
                oha, base + SEARCH, args.seconds, args.clients, True
            )

    print(f"{args.workers} workers, def: load test ...", flush=True)
    with server("def", args.workers, index) as base:
        results["load"]["workers"] = load_test(
            oha, base + SEARCH, args.seconds, args.clients, True
        )
        results["load"]["workers"]["workers"] = args.workers
    write("results.json", results)


def run_deployed(args: argparse.Namespace) -> None:
    base = args.url.rstrip("/")
    WORK.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=180) as client:
        client.get(f"{base}/health").raise_for_status()  # wakes a sleeping service
        stats = client.get(f"{base}/stats").json()
        pings: list[float] = []
        for _ in range(15):
            started = time.perf_counter()
            client.get(f"{base}/health").raise_for_status()
            pings.append(time.perf_counter() - started)
        one = [client.get(base + SEARCH).json()["took_ms"] for _ in range(5)]
    print(f"load test of {base} ...", flush=True)
    # here all clients talk to Render's proxy, which has one worker behind it
    result = load_test(
        checked_oha(base), base + SEARCH, args.seconds, args.clients, False
    )
    write(
        "deployed.json",
        {
            "url": base,
            "health_ms": statistics.median(pings) * 1000,
            "one_search_ms": statistics.median(one),
            "index": stats,
            "load": result,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 07 measurements")
    sub = parser.add_subparsers(dest="command", required=True)
    local = sub.add_parser("local")
    local.add_argument("--index", required=True)
    local.add_argument("--rounds", type=int, default=7)
    local.add_argument("--seconds", type=int, default=15)
    local.add_argument("--clients", type=int, default=50)
    local.add_argument("--workers", type=int, default=4)
    local.set_defaults(run=run_local)
    deployed = sub.add_parser("deployed")
    deployed.add_argument("--url", required=True)
    deployed.add_argument("--seconds", type=int, default=30)
    deployed.add_argument("--clients", type=int, default=20)
    deployed.set_defaults(run=run_deployed)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
