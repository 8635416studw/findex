"""Write the Lab 07 section of README.md from docs/lab07/*.json.

    uv run python scripts/add_lab07_readme.py

Every number comes from the measurements; running it again replaces the old
section. After `bench_lab07.py deployed` it also puts the public address at the
top of the README and fills the last row of the load test table.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
DOCS = ROOT / "docs" / "lab07"
START, END = "<!-- LAB7:START -->", "<!-- LAB7:END -->"
LIVE_START, LIVE_END = "<!-- LIVE:START -->", "<!-- LIVE:END -->"

Json = dict[str, Any]


def load(name: str) -> Json | None:
    path = DOCS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def need(name: str) -> Json:
    data = load(name)
    if data is None:
        raise SystemExit(f"docs/lab07/{name} not found: run bench_lab07.py first")
    return data


def ms(seconds: float) -> str:
    return f"{seconds * 1000:,.0f}"


def percent(new: float, old: float) -> str:
    """'12% more than' / '8% less than' / 'the same as', comparing new with old."""
    change = (new - old) / old * 100
    if abs(change) < 3:
        return "practically the same as"
    return f"{abs(change):.0f}% {'more' if change > 0 else 'less'} than"


# ---------------- the parts of the section ----------------


def built() -> list[str]:
    return [
        "### What I built",
        "",
        "| File | What it does |",
        "|---|---|",
        "| `src/findex/web/main.py` | The app. `lifespan` loads the index **once** "
        "from `Settings.index_path` and closes it at the end; a missing index stops "
        "the start, not the first search. |",
        "| `web/api.py` | `GET /search`, `/docs/{doc_id}`, `/stats`, `/health`. Types "
        "and limits in the signatures are the validation, the 422 answers and the "
        "page at `/docs`. |",
        "| `web/models.py` | Pydantic models, only at the HTTP border. Inside, the "
        "dataclasses of labs 02 and 03 are unchanged. |",
        "| `web/deps.py`, `web/settings.py` | `get_index` and `get_settings` for "
        "`Depends`; `Settings` reads `INDEX_PATH`, `PORT`, `LOG_LEVEL`, "
        "`CORPUS_NAME`, `THREADS` from the environment or `.env` "
        "(`.env.example`). |",
        "| `web/middleware.py`, `web/logs.py` | A request id for every request (also "
        "in the `X-Request-ID` header), one JSON log line per request on stdout, and "
        "for an unexpected exception the traceback in the log and a clean 500 with "
        "the id outside. |",
        "| `web/service.py` | Search, paging and text preparation without any web "
        "framework; the JSON and the HTML routes share it. |",
        "| `web/pages.py`, `templates/`, `static/` | The Jinja2 pages: `/` (search "
        "box, highlighted snippets, scores, page links) and `/doc/{doc_id}`. No "
        "JavaScript. |",
        "| `findex serve [--port 8000] [--workers 1]` | Starts uvicorn, so the CLI "
        "stays the way in. |",
        "| `Dockerfile`, `render.yaml` | Two-stage image from `uv.lock`, not root; "
        "the deployment settings. |",
        "| `tests/test_web_*.py` | `TestClient` with `dependency_overrides` and a tiny "
        "index in memory: success, paging, 422, 404, 503, a crash, start-up, HTML "
        "escaping. No index file is read. |",
        "",
        "```sh",
        "uv run findex index data/20news --out index.bin --positions",
        "cp .env.example .env                 # INDEX_PATH and the rest",
        "uv run findex serve --port 8000      # http://127.0.0.1:8000",
        "",
        'curl "http://127.0.0.1:8000/search?q=space+shuttle&k=3&page=2"',
        'curl "http://127.0.0.1:8000/search?q=nasa&k=abc"     # 422 and the reason',
        "curl http://127.0.0.1:8000/docs/42                   # one document",
        "```",
        "",
    ]


def decision(res: Json) -> list[str]:
    burst = res["burst"]
    n = burst["requests"]
    a, wide, d = burst["async def"], burst["def, 40 threads"], burst["def"]
    one = res["one_search_ms"]
    out = [
        "### `def` or `async def` for `/search`? Measured",
        "",
        f"{n} searches sent at the same moment to one worker, and `/health` asked "
        f"again and again while they ran (median of {burst['rounds']} rounds):",
        "",
        f"| `/search` written as | All {n} answered after (ms) | Median search (ms) | "
        "`/health` meanwhile, typical (ms) | slowest (ms) | answers |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    names = (
        ("`async def`", a),
        ("`def`, FastAPI's default pool of 40 threads", wide),
        ("`def`, a pool of 2 threads (this project)", d),
    )
    for name, row in names:
        out.append(
            f"| {name} | {ms(row['wall_s'])} | {ms(row['search_median_s'])} | "
            f"{ms(row['health_median_s'])} | {ms(row['health_max_s'])} | "
            f"{row['health_answers']:.0f} |"
        )
    share = min(1.0, a["health_max_s"] / a["wall_s"])
    ratio = a["health_max_s"] / d["health_max_s"]
    typical = wide["health_median_s"] / d["health_median_s"]
    out += [
        "",
        f"One search costs about {one:.0f} ms of pure Python (BM25, then snippets) and "
        "has nothing to `await`.",
        "",
        "- **`async def`** runs that work on the event loop itself. The searches run "
        "one after another and nothing else happens: `/health` waited up to "
        f"{ms(a['health_max_s'])} ms, {share:.0%} of the whole burst. This is the lab "
        "06 mistake, blocking code inside a coroutine.",
        "- **`def`** makes FastAPI run it in a thread pool, so the loop is free to "
        "answer. But threads do not make Python compute faster, they take turns on "
        "the GIL (lab 05). With the default pool all the searches and the event loop "
        "compete for it at once: a typical `/health` answer took "
        f"{ms(wide['health_median_s'])} ms, the slowest {ms(wide['health_max_s'])} ms, "
        f"and the burst took {percent(wide['wall_s'], a['wall_s'])} with `async def`.",
    ]
    if ratio >= 1.3:
        out.append(
            "- **`def` with 2 threads** keeps the loop free and leaves it only two "
            "rivals. Two searches run, the others wait in the queue without touching "
            f"the GIL. A typical `/health` answer took {ms(d['health_median_s'])} ms"
            + (
                f", {typical:.1f}x sooner than with 40 threads"
                if typical >= 1.3
                else ""
            )
            + f"; the slowest took {ms(d['health_max_s'])} ms, {ratio:.1f}x sooner "
            "than with `async def`. The price: the whole burst took "
            f"{ms(d['wall_s'])} ms against {ms(a['wall_s'])} ms."
        )
    else:
        out.append(
            "- **`def` with 2 threads** did not answer `/health` clearly sooner in "
            f"this measurement ({ms(d['health_max_s'])} ms against "
            f"{ms(a['health_max_s'])} ms), but its delay does not grow with the "
            "number of waiting searches, and that of `async def` does."
        )
    out += [
        "",
        "**Decision: plain `def`, pool of 2** (`THREADS`). The reason is not speed but "
        "that the server keeps answering: Render gives `/health` five seconds, and on "
        "its small free CPU a queue of searches in `async def` would use them up. The "
        "`async def` version exists only for this table, in "
        "`scripts/async_variant.py`.",
        "",
    ]
    return out


def load_table(res: Json, deployed: Json | None) -> list[str]:
    load_ = res["load"]
    a, d, w = load_["async def"], load_["def"], load_["workers"]
    machine = res["machine"]
    phys = machine.get("physical_cores")
    command = f"-z {a['seconds']}s -c {a['clients']} --disable-keepalive"
    tool = (
        f"`oha {command}` (oha {res['oha']})"
        if a["tool"] == "oha"
        else "the Python load generator in `scripts/bench_lab07.py`, which does the "
        f"same as `oha {command}` (`oha` itself could not run on this machine)"
    )
    rows: list[tuple[str, int, Json | None]] = [
        ("local, 1 worker, `async def`", a["clients"], a),
        ("local, 1 worker, `def`", d["clients"], d),
        (f"local, {w['workers']} workers, `def`", w["clients"], w),
        ("deployed, 1 worker, `def`", 20, deployed["load"] if deployed else None),
    ]
    out = [
        "### Load test",
        "",
        f"Local rows: {tool} after a 3 s warm-up. Deployed: 30 s with 20 clients. "
        f"Query `{res['query']}`, {res['index']['documents']:,} documents. Machine: "
        f"{machine['cpu']}, {machine['logical_cpus']} logical CPUs"
        + (f", {phys} physical cores" if phys else "")
        + f"; {machine['os']}; Python {machine['python']}.",
        "",
        "`--disable-keepalive` opens a new connection for every request, as new "
        "visitors do. With permanent connections the worker that wakes up first can "
        "accept nearly all 50 of them while the others stay idle, and the row with "
        "several workers becomes a lottery.",
        "",
        "| Target | Route | Concurrency | RPS | p50 (ms) | p95 (ms) | p99 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, clients, r in rows:
        numbers = (
            f"{r['rps']:.1f} | {r['p50_ms']:,.0f} | {r['p95_ms']:,.0f} | "
            f"{r['p99_ms']:,.0f}"
            if r
            else "not measured yet | | |"
        )
        out.append(f"| {name} | `/search` | {clients} | {numbers} |")
    bad = sum(r["not_200"] for _, _, r in rows if r)
    out += [
        "",
        "Every answer was a 200."
        if bad == 0
        else f"{bad} answers were not a 200 (see docs/lab07/).",
        "",
    ]
    return out


def explanation(res: Json, deployed: Json | None) -> list[str]:
    load_ = res["load"]
    a, d, w = load_["async def"], load_["def"], load_["workers"]
    one = res["one_search_ms"]
    gain = w["rps"] / d["rps"]
    n = w["workers"]
    out = [
        "**What explains each row** (labs 05 and 06):",
        "",
        "- **One worker, either way: the GIL.** One process computes one search at a "
        f"time, about {one:.0f} ms each, so about {1000 / one:.0f} per second is the "
        f"ceiling for both rows ({a['rps']:.0f} and {d['rps']:.0f}). The "
        f"{a['clients']} "
        f"clients stand in a queue, and p50 is the length of that queue: "
        f"{a['clients']} / {a['rps']:.0f} per second = "
        f"{a['clients'] / a['rps'] * 1000:,.0f} ms.",
        "- **`def` against `async def`: the thread pool.** It moves the work off the "
        f"event loop but cannot add computing power: {percent(d['rps'], a['rps'])} "
        "`async def` in requests per second. What it changed is in the table above "
        "this one: the loop still answers. In lab 06 waiting overlapped because "
        "waiting needs no GIL; here nobody waits, everybody computes.",
        f"- **{n} workers: several processes.** {n} processes have {n} GILs, and each "
        f"has its own index: {gain:.1f}x the requests per second, and p99 went from "
        f"{d['p99_ms']:,.0f} to {w['p99_ms']:,.0f} ms."
        + (
            f" Not {n}x, because the load generator, the system and the {n} workers "
            "share the same cores."
            if gain < 0.9 * n
            else ""
        )
        + f" The price is memory: {n} copies of the index.",
    ]
    if deployed:
        r = deployed["load"]
        there = deployed["one_search_ms"]
        possible = 100 / there  # 0.1 of a CPU = 100 ms of computing per second
        fits = 0.6 <= r["rps"] / possible <= 1.7
        way = deployed["health_ms"]
        out.append(
            "- **Deployed: a tenth of a CPU.** When the service is idle, one search "
            f"takes {there:.0f} ms there ({one:.0f} ms here), so the processor is "
            f"{'not slow' if there <= 1.5 * one else 'slower'}. But the free plan "
            "gives only 0.1 of it, about 100 ms of computing per second: 100 / "
            f"{there:.0f} = about {possible:.0f} searches per second"
            + (", close to" if fits else ", against")
            + f" the measured {r['rps']:.1f}. {r['clients']} clients queue for "
            f"{r['clients']} / {r['rps']:.1f} = {r['clients'] / r['rps']:.1f} s. A "
            f"round trip to `/health`, which computes nothing, takes {way:.0f} ms "
            f"from my laptop, so about {min(1.0, way / r['p50_ms']):.0%} of p50 is the "
            "way there and back and the rest is waiting for the CPU. More workers "
            "would not help here: they would share the same tenth."
        )
    out.append("")
    return out


def shipping(deployed: Json | None) -> list[str]:
    where = f"<{deployed['url']}>" if deployed else "(being deployed)"
    return [
        "### Docker and deployment",
        "",
        "```sh",
        "docker build -t findex .",
        "docker run -e INDEX_PATH=/app/index.bin -p 8000:8000 findex",
        "```",
        "",
        "- **Stage 1** has uv: it downloads the corpus, installs the exact versions "
        "from `uv.lock` and builds the index. **Stage 2** is a clean "
        "`python:3.13-slim` that receives only the finished environment, the index "
        "and the texts, and runs as the user `findex`, not root.",
        "- The layers go from what never changes (corpus) to what changes often "
        "(code), so a small edit does not download 20 Newsgroups again.",
        "- CI builds this image on every push, starts it with "
        "`docker run -e INDEX_PATH=...`, and checks `/health`, a search, and that the "
        "process is not root.",
        f"- **Render** runs it at {where}. `render.yaml` holds the settings: free "
        "plan, `healthCheckPath: /health`, configuration only in environment "
        "variables (Render adds `PORT`), and `autoDeployTrigger: commit`, which "
        "deploys every push to `main`. The JSON log lines are visible in its "
        "dashboard.",
        "- A free service sleeps after 15 minutes without visitors; the next visitor "
        "waits about a minute.",
        "",
    ]


def experiments(exp: Json, res: Json) -> list[str]:
    one, co, sl, mi = (
        exp["one_route"],
        exp["coercion"],
        exp["sleep"],
        exp["missing_index"],
    )
    d, w = res["load"]["def"], res["load"]["workers"]
    serve, direct = mi["findex serve"], mi["uvicorn"]
    return [
        "### Prove-it experiments",
        "",
        f"1. `?k=abc` on a one-route app: {one['status']}, "
        f"`{one['detail']['msg']}`, location `{'.'.join(one['detail']['loc'])}`. I "
        "wrote no check: it comes from `k: int`. FastAPI also wrote the `/docs` page, "
        "from the same signature.",
        f'2. `SearchResult(doc_id="12", score="0.9")` holds `{co["doc_id"]}` '
        f"({co['doc_id_type']}) and `{co['score']}` ({co['score_type']}): Pydantic "
        f'converts. `doc_id="twelve"` is a `ValidationError` (`{co["twelve"]}`).',
        f"3. `time.sleep({sl['seconds']:.0f})` with two clients at once: "
        f"{sl['async']:.1f} s in total when the route is `async def` (the second "
        f"client waits for the blocked loop), {sl['def']:.1f} s when it is `def` (two "
        "threads sleep at the same time; sleeping needs no GIL).",
        "4. `INDEX_PATH` names a file that does not exist: `findex serve` stops after "
        f"{serve['seconds']:.1f} s with exit code {serve['exit_code']} and one line "
        "(`index file not found`). Started as `uvicorn findex.web:app`, the lifespan "
        f"raises `FileNotFoundError` and uvicorn exits with code "
        f"{direct['exit_code']}. Both before the first request.",
        f"5. Load on `/search`: p50 {d['p50_ms']:,.0f} ms and p99 {d['p99_ms']:,.0f} "
        f"ms with 1 worker, {w['p50_ms']:,.0f} and {w['p99_ms']:,.0f} ms with "
        f"{w['workers']}.",
        "",
    ]


def reflection(res: Json) -> list[str]:
    burst = res["burst"]
    d, w = res["load"]["def"], res["load"]["workers"]
    return [
        "### Reflection",
        "",
        "1. *A request, there and back:* `curl` opens a TCP connection and sends text. "
        "**Uvicorn** owns the socket and the event loop, parses the HTTP and calls the "
        "app as **ASGI** says: `await app(scope, receive, send)`. **Starlette** passes "
        "it through the middleware and finds the route. **FastAPI** solves the "
        "dependencies and reads the parameters, **Pydantic** checks and converts them, "
        "and my `def` runs in a thread. On the way back Pydantic turns the returned "
        "model into JSON, Starlette makes the response, Uvicorn writes it to the "
        "socket.",
        "2. *WSGI and ASGI:* WSGI is one synchronous call per request, so a waiting "
        "request holds a whole thread or process. ASGI is an async callable that "
        "exchanges messages, so one event loop can hold thousands of open connections "
        "while they wait. It helps with waiting, not with computing.",
        "3. *`Query(10, ge=1, le=100)` and 422:* at import time FastAPI reads the "
        "signature, as `inspect` and `typing.get_type_hints` let anyone do (lab 04), "
        "and builds a Pydantic validator from the type and the limits. The text from "
        "the address goes through it before my function is called; if it fails, the "
        "errors become the 422 body.",
        "4. *Pydantic or dataclass:* Pydantic for data I did not make: parameters, "
        "environment, answers that promise a schema. Dataclasses for postings, hits "
        "and query trees that my own code builds. Checking hundreds of thousands of "
        "`Posting` objects again would cost time and find nothing.",
        "5. *`Depends`:* the route names what it needs, FastAPI calls that function "
        "first and passes the result. In tests `app.dependency_overrides[get_index] = "
        "lambda: small_index` replaces it; the route does not change and no file is "
        "read.",
        f"6. *30 ms of CPU work:* `def`. As `async def`, 50 requests would hold the "
        "loop for 50 x 30 ms = 1.5 s, and not even `/health` would be answered. In my "
        f"measurement {burst['requests']} searches blocked it for "
        f"{ms(burst['async def']['health_max_s'])} ms. `def` does not make them "
        "faster, it keeps the server alive meanwhile.",
        "7. *Config from the environment:* the same image must run in dev and in prod, "
        "so nothing inside it may differ; each place gives it its own `INDEX_PATH`, "
        "`PORT` and `LOG_LEVEL`. A `config.py` would mean another build per place, and "
        "sooner or later a secret in git.",
        f"8. *p99 with 1 and with {w['workers']} workers:* {d['p99_ms']:,.0f} ms and "
        f"{w['p99_ms']:,.0f} ms. With one process every request waits for all those "
        "before it, because only one thread holds the GIL. More processes compute at "
        "the same time, so the queue is shorter for everyone, most of all for the "
        "unlucky ones at its end.",
        "9. *What `/health` must check:* that this process can do its job, here that "
        "the index is in memory, and nothing slow. A route that always says 200 only "
        "proves that the port is open. Render asks every few seconds and waits up to "
        "five; a 503 counts as unhealthy, so a new version that cannot load its index "
        "never gets visitors (the old one keeps running), and a running instance that "
        "keeps failing is restarted.",
        "",
    ]


# ---------------- putting it into the README ----------------


def replace_block(text: str, start: str, end: str, block: str) -> str | None:
    if start not in text or end not in text:
        return None
    head, rest = text.split(start, 1)
    return head + block + rest.split(end, 1)[1]


def live_block(deployed: Json) -> str:
    url = deployed["url"]
    return "\n".join(
        [
            LIVE_START,
            f"**Live: <{url}>** ([API reference]({url}/docs), "
            f"[a search as JSON]({url}/search?q=space+shuttle)). The free server "
            "sleeps when nobody visits it, so the first page may take a minute.",
            LIVE_END,
        ]
    )


def main() -> None:
    res, exp, deployed = (
        need("results.json"),
        need("experiments.json"),
        load("deployed.json"),
    )
    section = "\n".join(
        [
            START,
            "## Lab 07: Search on the Web (FastAPI)",
            "",
            *built(),
            *decision(res),
            *load_table(res, deployed),
            *explanation(res, deployed),
            *shipping(deployed),
            *experiments(exp, res),
            *reflection(res),
            END,
        ]
    )
    text = README.read_text(encoding="utf-8")
    text = replace_block(text, START, END, section) or (
        text.rstrip() + "\n\n" + section + "\n"
    )
    if deployed:
        block = live_block(deployed)
        title = "# findex\n"
        text = replace_block(text, LIVE_START, LIVE_END, block) or text.replace(
            title, f"{title}\n{block}\n", 1
        )
    README.write_text(text, encoding="utf-8")
    print(f"README.md: Lab 07 section written ({len(section.splitlines())} lines)")


if __name__ == "__main__":
    main()
