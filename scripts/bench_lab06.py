"""Lab 06, M4: benchmark the crawler on the local mirror (scripts/mirror_site.py).

    uv run python scripts/bench_lab06.py run --corpus data/20news

`run` does everything and writes docs/lab06/:

  1. starts the mirror (a local website made from the corpus)
  2. the "prove it" experiments           -> experiments.json
  3. one warm-up crawl (not recorded)
  4. the same seed and --max-pages with concurrency 1, 5 and 20 (per-host 5),
     plus 20 with per-host 1, each --runs times in a fresh process
  5. one crawl in asyncio debug mode (does anything block the loop?)
  6. the same URLs fetched by 20 asyncio tasks vs 20 threads
  7. a crawl of the /faults/ pages (429, 503, timeout, redirect loop, 404,
     robots.txt)                            -> failure-demo.log
  8. `findex index` of the crawled JSONL + a search, outside any event loop
  9. the mirror's own counters (it counts requests to /private/: must be 0)
                                            -> results.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
from bench_lab05 import cpu_name, peak_rss_bytes, physical_cores, python_label

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "lab06"
WORK = ROOT / "data" / "lab06"
CONFIGS = [(1, 5), (5, 5), (20, 5), (20, 1)]  # (concurrency, per-host)
DELAY = 0.05  # seconds between requests to one host (it is my own server)
TIMEOUT = 5.0
SEARCH_QUERIES = ["space shuttle", "car engine", "windows"]


# ---------------- children: one measurement each ----------------


def child_crawl(args: argparse.Namespace) -> None:
    from findex.crawler import crawl_to_file

    summary = asyncio.run(
        crawl_to_file(
            [args.seed],
            Path(args.out),
            Path(args.log),
            max_pages=args.max_pages,
            concurrency=args.concurrency,
            per_host=args.per_host,
            delay=args.delay,
            timeout=args.timeout,
            allowed_domains=["127.0.0.1"],
        ),
        debug=args.debug,
    )
    result = {
        "concurrency": args.concurrency,
        "per_host": args.per_host,
        "pages": summary.pages,
        "fetched": summary.fetched,
        "errors": summary.errors,
        "retries": summary.retries,
        "robots_blocked": summary.robots_blocked,
        "bytes": summary.bytes,
        "wall_s": summary.wall_s,
        "pages_per_s": summary.pages_per_second,
        "peak_rss": peak_rss_bytes(),
        "slow_callbacks": summary.slow_callbacks,
        "threads": threading.active_count(),
    }
    print("RESULT " + json.dumps(result), flush=True)


def child_fetch(args: argparse.Namespace) -> None:
    """Fetch a list of URLs with 20 tasks (one thread) or 20 threads."""
    urls = Path(args.urls).read_text(encoding="utf-8").split()
    most_threads = threading.active_count()
    t0 = time.perf_counter()
    if args.mode == "async":

        async def main() -> int:
            limit = asyncio.Semaphore(args.workers)
            ok = 0

            async def one(client: httpx.AsyncClient, url: str) -> None:
                nonlocal ok
                async with limit:
                    response = await client.get(url)
                    ok += response.status_code == 200

            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                async with asyncio.TaskGroup() as tg:
                    for url in urls:
                        tg.create_task(one(client, url))
            return ok

        ok = asyncio.run(main())
    else:
        with httpx.Client(timeout=TIMEOUT) as client:

            def one(url: str) -> bool:
                return client.get(url).status_code == 200

            with ThreadPoolExecutor(args.workers) as pool:
                results = list(pool.map(one, urls))
                most_threads = max(most_threads, threading.active_count())
            ok = sum(results)
    wall = time.perf_counter() - t0
    result = {
        "mode": args.mode,
        "workers": args.workers,
        "urls": len(urls),
        "ok": ok,
        "wall_s": wall,
        "peak_rss": peak_rss_bytes(),
        "threads": max(most_threads, threading.active_count()),
    }
    print("RESULT " + json.dumps(result), flush=True)


# ---------------- orchestration ----------------


def env() -> dict[str, str]:
    e = dict(os.environ)
    extra = os.environ.get("PYTHONPATH", "")
    e["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT / "src"), extra) if p)
    e["PYTHONUTF8"] = "1"
    return e


def run_child(*args: str, timeout: float = 900) -> dict[str, Any]:
    cmd = [sys.executable, str(Path(__file__).resolve()), *args]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env(),
        timeout=timeout,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    raise RuntimeError(
        f"run failed ({' '.join(args)}), exit {proc.returncode}:\n"
        f"{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
    )


def start_mirror(corpus: Path) -> tuple[subprocess.Popen[str], dict[str, Any]]:
    proc = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "scripts" / "mirror_site.py"),
            "--corpus",
            str(corpus),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        env=env(),
    )
    assert proc.stdout is not None
    deadline = time.time() + 300
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        if line.startswith("READY "):
            return proc, json.loads(line[len("READY ") :])
    proc.kill()
    raise RuntimeError("the mirror site did not start")


def crawl_args(
    seed: str, c: int, p: int, max_pages: int, name: str, *extra: str
) -> list[str]:
    return [
        "child-crawl",
        "--seed",
        seed,
        "--concurrency",
        str(c),
        "--per-host",
        str(p),
        "--max-pages",
        str(max_pages),
        "--delay",
        str(DELAY),
        "--timeout",
        str(TIMEOUT),
        "--out",
        str(WORK / f"{name}.jsonl"),
        "--log",
        str(WORK / f"{name}.log"),
        *extra,
    ]


def index_and_search(jsonl: Path) -> dict[str, Any]:
    """Outside the event loop, like `findex index` and `findex search`."""
    from findex.corpus import iter_paths
    from findex.parallel import build_parallel
    from findex.rank import search
    from findex.store import save

    t0 = time.perf_counter()
    index, _ = build_parallel(list(iter_paths(jsonl)), "serial")
    build_s = time.perf_counter() - t0
    save(index, WORK / "crawl.bin")
    out: dict[str, Any] = {
        "docs": index.num_docs,
        "terms": len(index),
        "build_s": build_s,
        "searches": [],
    }
    for query in SEARCH_QUERIES:
        hits = search(index, query, k=3)
        out["searches"].append(
            {
                "query": query,
                "hits": [{"title": h.title, "score": round(h.score, 2)} for h in hits],
            }
        )
    return out


def run(args: argparse.Namespace) -> None:
    from findex.crawler.fetch import USER_AGENT

    corpus = Path(args.corpus)
    if not corpus.exists():
        sys.exit(f"corpus not found: {corpus}")
    WORK.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("starting the local mirror site ...", flush=True)
    server, info = start_mirror(corpus)
    home = info["home"]
    results: dict[str, Any] = {
        "machine": {
            "cpu": cpu_name(),
            "logical_cpus": os.cpu_count(),
            "physical_cores": physical_cores(),
            "os": platform.platform(),
            "python": python_label(),
        },
        "mirror": {**info, "latency_s": [0.05, 0.15], "hosts": len(info["ports"])},
        "settings": {
            "max_pages": args.max_pages,
            "delay_s": DELAY,
            "timeout_s": TIMEOUT,
            "runs": args.runs,
            "user_agent": USER_AGENT,
        },
        "configs": [],
    }
    try:
        with httpx.Client(timeout=10) as http:
            results["robots_txt"] = http.get(f"{home}robots.txt").text
        print(f"mirror: {info['docs']:,} posts on ports {info['ports']}", flush=True)

        print("experiments ...", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "experiments_lab06.py"),
                "--mirror",
                home,
                "--out",
                str(OUT_DIR / "experiments.json"),
            ],
            check=True,
            env=env(),
            timeout=600,
        )

        print("warm-up crawl (not recorded) ...", flush=True)
        run_child(*crawl_args(home, 20, 5, args.max_pages, "warmup"))

        for c, p in CONFIGS:
            runs: list[dict[str, Any]] = []
            for r in range(args.runs):
                name = f"crawl-c{c}-p{p}"
                res = run_child(*crawl_args(home, c, p, args.max_pages, name))
                runs.append(res)
                print(
                    f"  concurrency {c:>2}, per-host {p}: run {r + 1}/{args.runs}: "
                    f"{res['pages']} pages in {res['wall_s']:.2f} s "
                    f"({res['pages_per_s']:.1f}/s), {res['errors']} errors, "
                    f"rss {res['peak_rss'] / 2**20:.0f} MiB",
                    flush=True,
                )
            results["configs"].append({"concurrency": c, "per_host": p, "runs": runs})

        print("debug-mode crawl ...", flush=True)
        results["debug"] = run_child(
            *crawl_args(home, 20, 5, args.max_pages, "debug", "--debug")
        )
        print(f"  slow callbacks: {results['debug']['slow_callbacks']}", flush=True)

        print("asyncio vs threads on the same URLs ...", flush=True)
        crawled = WORK / "crawl-c20-p5.jsonl"
        urls = [
            json.loads(line)["url"]
            for line in crawled.read_text(encoding="utf-8").splitlines()
        ]
        url_file = WORK / "urls.txt"
        url_file.write_text("\n".join(urls), encoding="utf-8")
        compare: dict[str, list[dict[str, Any]]] = {"async": [], "threads": []}
        for _ in range(args.runs):
            for mode in ("async", "threads"):
                compare[mode].append(
                    run_child(
                        "child-fetch",
                        "--mode",
                        mode,
                        "--urls",
                        str(url_file),
                        "--workers",
                        "20",
                    )
                )
        results["fetch_compare"] = compare
        for mode, rows in compare.items():
            wall = statistics.median(r["wall_s"] for r in rows)
            print(f"  {mode}: {wall:.2f} s", flush=True)

        print("failure demo (429, 503, timeout, redirect loop, 404) ...", flush=True)
        faults = f"http://127.0.0.1:{info['ports'][0]}/faults/"
        demo = run_child(
            "child-crawl",
            "--seed",
            faults,
            "--concurrency",
            "5",
            "--per-host",
            "2",
            "--max-pages",
            "50",
            "--delay",
            str(DELAY),
            "--timeout",
            "2",
            "--out",
            str(WORK / "failure-demo.jsonl"),
            "--log",
            str(WORK / "failure-demo.log"),
        )
        results["failure_demo"] = demo
        shutil.copyfile(WORK / "failure-demo.log", OUT_DIR / "failure-demo.log")

        with httpx.Client(timeout=10) as http:
            results["server_stats"] = http.get(f"{home}__stats").json()

        print("indexing the crawled pages (outside the event loop) ...", flush=True)
        results["index"] = index_and_search(crawled)
        print(
            f"  {results['index']['docs']} docs indexed in "
            f"{results['index']['build_s']:.2f} s",
            flush=True,
        )
    finally:
        server.kill()
        server.wait(timeout=30)
    (OUT_DIR / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(f"done: {OUT_DIR / 'results.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 06 benchmark")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--corpus", default="data/20news")
    p_run.add_argument("--max-pages", type=int, default=300)
    p_run.add_argument("--runs", type=int, default=3)

    p_crawl = sub.add_parser("child-crawl")
    p_crawl.add_argument("--seed", required=True)
    p_crawl.add_argument("--concurrency", type=int, required=True)
    p_crawl.add_argument("--per-host", type=int, required=True)
    p_crawl.add_argument("--max-pages", type=int, required=True)
    p_crawl.add_argument("--delay", type=float, required=True)
    p_crawl.add_argument("--timeout", type=float, required=True)
    p_crawl.add_argument("--out", required=True)
    p_crawl.add_argument("--log", required=True)
    p_crawl.add_argument("--debug", action="store_true")

    p_fetch = sub.add_parser("child-fetch")
    p_fetch.add_argument("--mode", choices=["async", "threads"], required=True)
    p_fetch.add_argument("--urls", required=True)
    p_fetch.add_argument("--workers", type=int, default=20)

    args = parser.parse_args()
    if args.command == "run":
        run(args)
    elif args.command == "child-crawl":
        child_crawl(args)
    else:
        child_fetch(args)


if __name__ == "__main__":
    main()
