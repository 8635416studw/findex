"""Write the Lab 06 section of docs/lab-reports.md from docs/lab06/*.json.

    uv run python scripts/add_lab06_readme.py

Every number comes from the measurements; running it again replaces the
old section.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "docs" / "lab-reports.md"
DOCS = ROOT / "docs" / "lab06"
START, END = "<!-- LAB6:START -->", "<!-- LAB6:END -->"
FAILURE_WORDS = ("RETRY", "ERROR", "SKIP", "REDIRECT", "STATUS 404", "STATUS 302")


def med(values: list[float]) -> float:
    return statistics.median(values)


def load(name: str) -> dict[str, Any]:
    path = DOCS / name
    if not path.exists():
        raise SystemExit(f"{path} not found: run bench_lab06.py first")
    return json.loads(path.read_text(encoding="utf-8"))


def row(config: dict[str, Any]) -> dict[str, float]:
    runs: list[dict[str, Any]] = config["runs"]
    return {
        "c": config["concurrency"],
        "p": config["per_host"],
        "pages": med([r["pages"] for r in runs]),
        "wall": med([r["wall_s"] for r in runs]),
        "wall_min": min(r["wall_s"] for r in runs),
        "wall_max": max(r["wall_s"] for r in runs),
        "pps": med([r["pages_per_s"] for r in runs]),
        "errors": med([r["errors"] for r in runs]),
        "rss": med([r["peak_rss"] for r in runs]) / 2**20,
        "retries": med([r["retries"] for r in runs]),
    }


def failure_lines() -> list[str]:
    path = DOCS / "failure-demo.log"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line for line in lines if any(w in line for w in FAILURE_WORDS)]


def build_section() -> str:
    res = load("results.json")
    exp = load("experiments.json")
    machine: dict[str, Any] = res["machine"]
    settings: dict[str, Any] = res["settings"]
    mirror: dict[str, Any] = res["mirror"]
    rows = [row(c) for c in res["configs"]]
    by = {(int(r["c"]), int(r["p"])): r for r in rows}
    one, five, twenty = by[(1, 5)], by[(5, 5)], by[(20, 5)]
    narrow = by.get((20, 1))
    fc = res["fetch_compare"]
    a_wall = med([r["wall_s"] for r in fc["async"]])
    t_wall = med([r["wall_s"] for r in fc["threads"]])
    a_threads = max(r["threads"] for r in fc["async"])
    t_threads = max(r["threads"] for r in fc["threads"])
    a_rss = med([r["peak_rss"] for r in fc["async"]]) / 2**20
    t_rss = med([r["peak_rss"] for r in fc["threads"]]) / 2**20
    debug = res["debug"]
    idx = res["index"]
    stats = res.get("server_stats", {})
    private_hits = stats.get("counters", {}).get("private", 0)
    lat = mirror["latency_s"]
    hosts = mirror["hosts"]
    delay = settings["delay_s"]

    out: list[str] = [START, "## Lab 06: Async Crawler (asyncio)", ""]
    out += [
        "### What I built",
        "",
        "- `src/findex/crawler/fetch.py`: `fetch(client, url, timeout=10.0)` "
        "under `asyncio.timeout`; records status, bytes, elapsed time and "
        "attempts. 429, 5xx, timeouts and broken connections are retried, at "
        "most 3 attempts, waiting `min(cap, base * 2**attempt) + jitter`; a "
        "`Retry-After` header (seconds or HTTP date) replaces that wait; "
        "other 4xx are never retried.",
        "- `crawler/robots.py`: `RobotsCache` downloads `robots.txt` once per "
        "host (workers arriving at the same time share one download) and "
        "answers `allowed(url)`; a missing robots.txt allows everything, an "
        "unreachable one disallows the host (RFC 9309).",
        "- `crawler/crawl.py`: `crawl(seeds, max_pages, concurrency, per_host, "
        "allowed_domains)` is an **async generator**. Frontier = "
        "`asyncio.Queue`; `concurrency` workers in one `TaskGroup`; a "
        "per-host semaphore + minimum delay between requests to the same "
        "host, then a global semaphore; URL canonicalization "
        "(`crawler/urls.py`) and a `seen` set (no URL fetched twice); links "
        "and text via `html.parser` (`crawler/html.py`); redirects followed "
        "by the worker (loops detected); at `max_pages` the workers are "
        "cancelled and the client is closed.",
        f"- User-Agent: `{settings['user_agent']}`.",
        "- **`findex crawl <seed> [--max-pages 500] [--concurrency 10] "
        "[--per-host 2] [--delay 0.25] [--out data/crawl.jsonl] "
        "[--log crawl.log] [--debug]`**: writes one JSON line per page as it "
        "arrives (`id`, `url`, `title`, `text`, `fetched_at`; nothing is kept "
        "in memory), a `rich` live table (pages, pages/s, requests in flight, "
        "errors, queue depth, retries) and `crawl.log` with every URL's "
        "status. `iter_documents` (lab 01) reads the JSONL; `findex index "
        "data/crawl.jsonl` indexes it after the crawl, outside the event "
        "loop; search snippets read the text back from the JSONL line.",
        "- Tests use `httpx.MockTransport` only (no network): retries and "
        "their exact waits, `Retry-After`, timeouts, robots.txt, "
        "canonicalization, the HTML parser, and a fake site that checks "
        "concurrency limits, per-host delay, no duplicate fetches, "
        "`max_pages`, redirect loops, a clean early exit, and "
        "`findex crawl` -> `findex index` -> `findex search`.",
        "",
        "```sh",
        "uv run python scripts/mirror_site.py --corpus data/20news   "
        "# prints the address",
        "uv run findex crawl http://127.0.0.1:PORT/ --max-pages 300 -c 20 "
        "--per-host 5 --delay 0.05",
        "uv run findex index data/crawl.jsonl --out crawl.bin",
        'uv run findex search crawl.bin "space shuttle"',
        "uv run python scripts/bench_lab06.py run --corpus data/20news",
        "```",
        "",
    ]

    out += [
        "### What I crawl, and why that is allowed",
        "",
        "A **local mirror**: `scripts/mirror_site.py` serves the 20 Newsgroups "
        f"posts from my own corpus folder as a small website ({mirror['docs']:,} "
        "post pages, group pages with paging, links between posts) on "
        f"`127.0.0.1` only, on {hosts} ports at once, so the crawler sees "
        f"{hosts} hosts. It is my own server on my own machine: no one else's "
        "site gets any load and no permission is needed; it also makes every "
        "benchmark run crawl the same pages. Its `robots.txt`:",
        "",
        "```",
        res.get("robots_txt", "").rstrip(),
        "```",
        "",
        f"The crawler obeyed it: the mirror counted **{private_hits}** requests "
        "to `/private/`. Localhost answers in microseconds, so the mirror "
        f"waits a random {lat[0] * 1000:.0f}-{lat[1] * 1000:.0f} ms before "
        "each answer, like a server across the internet: that waiting is what "
        f"asyncio overlaps. Politeness settings for my own server: at most "
        f"5 requests at once per host and {delay * 1000:.0f} ms between "
        "request starts to one host (for a real site I would use "
        "`--per-host 2 --delay 0.25` or slower, and follow its Crawl-delay).",
        "",
    ]

    phys = machine.get("physical_cores")
    out += [
        "### Benchmark",
        "",
        f"Machine: {machine['cpu']}, {machine['logical_cpus']} logical CPUs"
        + (f", {phys} physical cores" if phys else "")
        + f"; {machine['os']}; Python {machine['python']}. Same seed (the "
        f"mirror's home page) and `--max-pages {settings['max_pages']}` in "
        f"every run; each row is the median of {settings['runs']} runs, each "
        "run in a fresh process (peak RSS is per run). One warm-up crawl "
        "first.",
        "",
        "| Concurrency | Per-host limit | Pages | Wall (s) | Wall min-max | "
        "Pages/s | Errors | Retries | Peak RSS (MiB) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        out.append(
            f"| {r['c']:.0f} | {r['p']:.0f} | {r['pages']:.0f} | {r['wall']:.2f} | "
            f"{r['wall_min']:.2f}-{r['wall_max']:.2f} | {r['pps']:.1f} | "
            f"{r['errors']:.0f} | {r['retries']:.0f} | {r['rss']:.0f} |"
        )
    out += [
        "",
        f"Same {fc['async'][0]['urls']} URLs fetched with 20 at a time, no "
        "politeness limits:",
        "",
        "| Approach | Wall (s) | Threads | Peak RSS (MiB) |",
        "|---|---:|---:|---:|",
        f"| 20 asyncio tasks, one thread | {a_wall:.2f} | {a_threads} | {a_rss:.0f} |",
        f"| 20 threads (ThreadPoolExecutor) | {t_wall:.2f} | {t_threads} | "
        f"{t_rss:.0f} |",
        "",
        f"Debug run (`asyncio.run(..., debug=True)`, concurrency 20): "
        f'**{debug["slow_callbacks"]}** "slow callback" warnings, i.e. no '
        "coroutine held the event loop for more than 0.1 s. (Experiment 5 "
        "below shows what such a warning looks like.)",
        "",
    ]

    speed20 = one["wall"] / twenty["wall"]
    out += [
        "### Why",
        "",
        "**Why 20 requests in one thread beat the lab 05 approach for this "
        "work.** A crawler spends almost all its time waiting: at concurrency "
        f"1, {one['pages']:.0f} pages took {one['wall']:.1f} s, about "
        f"{one['wall'] / max(one['pages'], 1) * 1000:.0f} ms per page, nearly "
        "all of it the server's answer time. `await` on a socket hands control "
        "back to the event loop, which starts other requests and resumes each "
        "coroutine when the OS reports its socket readable. So 20 waits "
        f"overlap: **{speed20:.1f}x faster** at concurrency 20 "
        f"({twenty['wall']:.2f} s), with {twenty['rss']:.0f} MiB and one "
        "thread. In lab 05 the work was CPU-bound tokenizing: there is "
        "nothing to wait for, threads only took turns on the GIL, and only "
        "extra processes helped. Here 20 threads would also overlap the "
        f"waiting (the table above: {t_wall:.2f} s vs {a_wall:.2f} s), but they "
        f"need {t_threads} OS threads, each with its own stack, while asyncio "
        "needs one, and a coroutine costs a few KB, so the same design scales "
        "to thousands of connections. Processes would add start-up and "
        "pickling for no gain: the CPU is idle anyway.",
        "",
    ]
    gain = five["wall"] / twenty["wall"]
    if narrow:
        out += [
            "**What the per-host limit costs, and why it stays.** With "
            f"concurrency 20 but only 1 request at a time per host, the crawl "
            f"took {narrow['wall']:.2f} s instead of {twenty['wall']:.2f} s "
            f"({narrow['wall'] / twenty['wall']:.1f}x slower): {hosts} hosts x 1 "
            f"= at most {hosts} requests in flight, so {20 - hosts} workers mostly "
            f"wait. Going from 5 to 20 workers gained only {gain:.1f}x "
            f"({five['wall']:.2f} s -> {twenty['wall']:.2f} s) because the "
            f"{delay * 1000:.0f} ms minimum gap caps each host at "
            f"{1 / delay:.0f} requests/s. That ceiling is the point: a "
            "global limit only protects ME (sockets, memory); the per-host "
            "limit and delay protect each SERVER, which would otherwise get "
            "all 20 requests at once from one client. Without it a crawler "
            "is a small denial-of-service attack, gets 429s and bans, and "
            "breaks the trust that `robots.txt` is based on.",
            "",
        ]
    out += [
        "**Where the loop would block if indexing ran inline.** The event "
        "loop runs one callback at a time and only switches at an `await`. "
        f"Indexing the {idx['docs']} crawled pages took {idx['build_s']:.2f} s "
        "of pure CPU with no `await` inside: run in a worker, it would freeze "
        "the loop for that long; no socket would be read, every in-flight "
        "request would sit unanswered (and could hit its timeout), the "
        "per-host timers would fire late and the live display would stop. "
        "And it grows with the corpus (the full corpus took seconds in lab "
        "05). So the crawler only writes JSONL; `findex index` runs after "
        "`asyncio.run` has returned. If CPU work had to happen during the "
        "crawl, it would go to `loop.run_in_executor` with a "
        "`ProcessPoolExecutor` (or `asyncio.to_thread` on 3.13t), which the "
        "crawler already does for HTML pages over 512 KB.",
        "",
    ]
    if idx.get("searches"):
        found = [s for s in idx["searches"] if s["hits"]]
        if found:
            s = found[0]
            hits = "; ".join(f"{h['title']} ({h['score']})" for h in s["hits"])
            out += [f"Search in the crawled index, `{s['query']}`: {hits}.", ""]

    lines = failure_lines()
    demo = res["failure_demo"]
    out += [
        "### Handled failures (from crawl.log)",
        "",
        "A crawl that starts at the mirror's `/faults/` page, where every link "
        "misbehaves on purpose (`--timeout 2`). Full log: "
        "[docs/lab06/failure-demo.log](lab06/failure-demo.log).",
        "",
        "```",
        *lines,
        "```",
        "",
        "- **429 Too Many Requests**: the server sent `Retry-After: 1`, so the "
        "crawler waited exactly 1 s instead of its own backoff, twice, and the "
        "third attempt got the page.",
        "- **503**: retried after an exponential backoff with jitter; the "
        "second attempt worked.",
        "- **Timeout**: the page never answers; each attempt is cut by "
        "`asyncio.timeout` after 2 s, retried with growing waits, and after 3 "
        "attempts recorded as an error. The other workers kept going the whole "
        "time.",
        "- **Redirect loop**: loop-a -> loop-b -> loop-a. loop-b redirects to "
        "a URL already in `seen`, so the worker stops instead of bouncing "
        "forever.",
        "- **404** is final (not retried) and **/private/** was never "
        "requested (robots.txt).",
        f"- The demo crawl finished by itself in {demo['wall_s']:.1f} s: "
        f"{demo['errors']} errors, {demo['retries']} retries, "
        f"{demo['robots_blocked']} URL blocked by robots.txt.",
        "",
    ]

    co, sl, tg, cl = exp["coroutine"], exp["sleeps"], exp["taskgroup"], exp["clients"]
    dbg = exp["debug"]["warnings"]
    out += [
        "### Prove-it experiments",
        "",
        f"1. `answer()` without `await` returns a `{co['calling_answer_returns']}` "
        "object and runs nothing; dropping it gives "
        f"`RuntimeWarning: {co['warning']}`; `asyncio.run(answer())` returns "
        f"{co['asyncio_run_returns']}. Same as lab 01: calling a generator "
        f"function returns a `{co['calling_generator_function_returns']}` and "
        "runs nothing until someone asks for the next value.",
        f"2. Three `asyncio.sleep(1)`: one after another {sl['sequential_s']:.2f} "
        f"s, in a TaskGroup {sl['taskgroup_s']:.2f} s (they wait together), in "
        f"a TaskGroup with `time.sleep(1)` {sl['taskgroup_time_sleep_s']:.2f} s: "
        "`time.sleep` never gives control back, so the tasks run one after "
        "another.",
        f"3. One task raises after 0.1 s, the other would sleep 10 s: the block "
        f"ended after {tg['seconds']:.2f} s; the TaskGroup cancelled the "
        f"sleeper and raised `{tg['type']}` with {', '.join(tg['inner'])}, "
        "caught with `except* ValueError`.",
        f"4. {cl['urls']} requests one after another: a new `AsyncClient` per "
        f"request {cl['new_client_each_s']:.2f} s, one shared client "
        f"{cl['shared_client_s']:.2f} s (it reuses the open connection; on "
        "localhost a new connection is cheap, over the internet with TLS it "
        "costs a round trip or three).",
        "5. Debug mode with `time.sleep(0.5)` in a coroutine: "
        + (f"`{dbg[0][:160]}...`" if dbg else "(no warning captured)"),
        "",
    ]

    out += [
        "### Reflection",
        "",
        "1. *The event loop:* a loop over ready callbacks plus a selector "
        "(epoll / IOCP). `await reader.read()` registers the socket and "
        "suspends the coroutine; the loop runs others; when the OS says the "
        "socket is readable, the loop schedules the coroutine to continue "
        "right after its `await`.",
        "2. *Cooperative vs preemptive:* cooperative switches only at "
        "`await`, so code between two awaits is never interrupted (few "
        "locks needed), but one blocking call freezes everything. Preemptive "
        "threads survive a blocking call, but can be interrupted anywhere "
        "(races, locks). asyncio needs a lock again when a check and its "
        "update are separated by an `await`.",
        "3. *`time.sleep(1)` in one worker:* the other 19 stop for 1 s, "
        "because the loop never gets control back. Use `await "
        "asyncio.sleep(1)`, which suspends only this coroutine and lets the "
        "loop run the rest.",
        "4. *`async def` vs generators:* both are functions that can pause; "
        "a coroutine is a generator-like object paused at `await` (built on "
        "the same machinery as `yield`). Calling `fetch(url)` only creates "
        "that object; nothing runs until it is awaited or wrapped in a task.",
        "5. *TaskGroup vs gather:* if one task fails, a TaskGroup cancels "
        "its siblings, waits for them and raises an `ExceptionGroup` with "
        "every failure; `gather` returns the first error and leaves the "
        "others running. An `ExceptionGroup` holds several exceptions at "
        "once; `except*` handles them by type.",
        "6. *Concurrency 20 in one thread fast, lab 05 threads not:* the "
        "crawler waits on the network and the GIL is not needed while "
        "waiting; the indexer computed in Python bytecode all the time and "
        "the GIL let one thread do that at a time.",
        "7. *`CancelledError` is a `BaseException`* so `except Exception` "
        "does not swallow it: cancelling must reach the task. A worker that "
        "caught it would ignore the stop at `max_pages`, and the TaskGroup "
        "would wait for it forever. My workers catch `Exception` for one "
        "broken page and let cancellation through.",
        "8. *Per-host vs global semaphore:* global caps my own resources "
        "(sockets, memory); per-host caps the load on each server. Both: "
        "many hosts in parallel, none flooded. `Retry-After` replaces my "
        "guessed backoff with the server's own number.",
        "9. *CPU work during the crawl:* in a `ProcessPoolExecutor` via "
        "`loop.run_in_executor` (or threads on a free-threaded build), never "
        "inline in a coroutine.",
        "",
        END,
    ]
    return "\n".join(out)


def main() -> None:
    section = build_section()
    text = README.read_text(encoding="utf-8")
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        text = head + section + tail
    else:
        text = text.rstrip() + "\n\n" + section + "\n"
    README.write_text(text, encoding="utf-8")
    print(f"docs/lab-reports.md: Lab 06 written ({len(section.splitlines())} lines)")


if __name__ == "__main__":
    main()
