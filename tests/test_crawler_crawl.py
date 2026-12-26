"""Lab 06, M2 + M3: crawl() against a fake site served by httpx.MockTransport.

The fake site waits a little before each answer (like a real server) and
records every request, so the tests can check politeness: how many requests
ran at once, per host and in total, how far apart they started, and that no
URL was requested twice.
"""

import asyncio
import importlib
import json
import logging
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from findex.cli import app
from findex.crawler import CrawlStats, crawl, crawl_to_file

# `findex.crawler.crawl` the attribute is the crawl() function; get the module
crawl_module = importlib.import_module("findex.crawler.crawl")
runner = CliRunner()
HOME = "http://a.test/"
N = 30


def html(title: str, body: str = "", links: list[str] | None = None) -> str:
    anchors = "".join(f'<a href="{href}">{href}</a> ' for href in links or [])
    head = f"<html><head><title>{title}</title></head>"
    return f"{head}<body><p>{body}</p>{anchors}</body></html>"


class FakeSite:
    def __init__(self, latency: float = 0.01) -> None:
        self.latency = latency
        self.pages: dict[str, httpx.Response] = {}
        self.requests: list[str] = []
        self.active = 0
        self.max_active = 0
        self.active_host: Counter[str] = Counter()
        self.max_host: Counter[str] = Counter()
        self.starts: defaultdict[str, list[float]] = defaultdict(list)
        self.robots = "User-agent: *\nDisallow: /private/\n"

    def page(self, url: str, title: str, body: str = "", links=None) -> None:
        self.pages[url] = httpx.Response(
            200,
            text=html(title, body, links),
            headers={"content-type": "text/html; charset=utf-8"},
        )

    def redirect(self, url: str, to: str, status: int = 302) -> None:
        self.pages[url] = httpx.Response(status, headers={"location": to})

    async def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        host = request.url.netloc.decode()
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text=self.robots)
        self.requests.append(url)
        self.starts[host].append(time.perf_counter())
        self.active += 1
        self.active_host[host] += 1
        self.max_active = max(self.max_active, self.active)
        self.max_host[host] = max(self.max_host[host], self.active_host[host])
        try:
            await asyncio.sleep(self.latency)
            if "boom" in url:
                raise RuntimeError("the handler itself crashed")
            response = self.pages.get(url)
            if response is None:
                return httpx.Response(404, text="not found")
            return httpx.Response(
                response.status_code, headers=response.headers, content=response.content
            )
        finally:
            self.active -= 1
            self.active_host[host] -= 1

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))


def chain_site(**kwargs: float) -> FakeSite:
    """Home links to N pages; pages link to each other with messy spellings."""
    site = FakeSite(**kwargs)
    links = [f"/p/{i}" for i in range(N)]
    links += ["http://other.test/x", "mailto:me@a.test", "/private/secret"]
    site.page(HOME, "Home", "welcome", links)
    for i in range(N):
        site.page(
            f"http://a.test/p/{i}",
            f"Page {i}",
            f"text of page {i}",
            [
                f"/p/{(i + 1) % N}",
                f"/p/{(i + 1) % N}/",  # trailing slash: same page
                f"/p/{(i + 1) % N}#part",  # fragment: same page
                "HTTP://A.TEST/",  # case: same page
                "/q?b=2&a=1",
                "/q?a=1&b=2",  # same query, other order
            ],
        )
    site.page("http://a.test/q?a=1&b=2", "Query page")
    return site


def collect(site: FakeSite, **kwargs: object) -> tuple[list, CrawlStats]:
    stats = CrawlStats()

    async def go():
        async with site.client() as client:
            return [
                page
                async for page in crawl([HOME], client=client, stats=stats, **kwargs)
            ]

    return asyncio.run(go()), stats


def test_every_page_once_and_the_rules_hold() -> None:
    site = chain_site()
    pages, stats = collect(site, max_pages=100, concurrency=5, per_host=5, delay=0.0)
    urls = [p.url for p in pages]
    assert len(urls) == len(set(urls)) == N + 2  # home + N pages + query page
    counts = Counter(site.requests)
    assert max(counts.values()) == 1  # no URL requested twice
    assert not any("other.test" in u for u in site.requests)  # allowlist
    assert not any("/private/" in u for u in site.requests)  # robots.txt
    assert stats.robots_blocked == 1
    assert site.max_active <= 5
    assert site.max_active == 5  # and it really ran 5 at once
    page = next(p for p in pages if p.url == "http://a.test/p/3")
    assert page.title == "Page 3" and "text of page 3" in page.text
    assert page.fetched_at.endswith("+00:00")


def test_per_host_limit_and_minimum_delay() -> None:
    site = chain_site()
    collect(site, max_pages=12, concurrency=10, per_host=2, delay=0.2)
    assert site.max_host["a.test"] <= 2
    starts = sorted(site.starts["a.test"])
    gaps = [b - a for a, b in zip(starts, starts[1:], strict=False)]
    assert min(gaps) >= 0.15  # 0.2 s apart (minus timer noise)


def test_stops_exactly_at_max_pages() -> None:
    site = chain_site()
    pages, stats = collect(site, max_pages=7, concurrency=10, per_host=10, delay=0)
    assert len(pages) == 7 and stats.pages == 7


def test_redirect_loop_is_detected_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    site = FakeSite()
    site.page(HOME, "Home", links=["/loop-a"])
    site.redirect("http://a.test/loop-a", "/loop-b")
    site.redirect("http://a.test/loop-b", "/loop-a")
    with caplog.at_level(logging.INFO, logger="findex.crawler"):
        pages, _ = collect(site, max_pages=10, delay=0)
    assert [p.url for p in pages] == [HOME]
    assert site.requests.count("http://a.test/loop-a") == 1
    assert site.requests.count("http://a.test/loop-b") == 1
    assert "redirect loop" in caplog.text


def test_too_many_redirects() -> None:
    site = FakeSite()
    site.page(HOME, "Home", links=["/r/0"])
    for i in range(10):
        site.redirect(f"http://a.test/r/{i}", f"/r/{i + 1}")
    _, stats = collect(site, max_pages=10, delay=0, max_redirects=3)
    assert stats.errors == 1
    assert "http://a.test/r/4" not in site.requests  # 3 hops, then it stops


def test_redirect_to_the_same_page_with_a_slash() -> None:
    site = FakeSite()
    site.page(HOME, "Home", links=["/docs"])
    site.redirect("http://a.test/docs", "/docs/", status=301)
    site.page("http://a.test/docs/", "Docs")
    pages, _ = collect(site, max_pages=10, delay=0)
    assert {p.url: p.title for p in pages} == {
        HOME: "Home",
        "http://a.test/docs": "Docs",
    }


def test_errors_are_counted_and_the_crawl_goes_on(
    caplog: pytest.LogCaptureFixture,
) -> None:
    site = FakeSite()
    site.page(HOME, "Home", links=["/missing", "/boom", "/fine"])
    site.page("http://a.test/fine", "Fine")
    with caplog.at_level(logging.INFO, logger="findex.crawler"):
        pages, stats = collect(site, max_pages=10, delay=0)
    assert {p.url for p in pages} == {HOME, "http://a.test/fine"}
    assert stats.errors == 2  # the 404 and the crashing handler
    assert "STATUS 404" in caplog.text and "crashed" in caplog.text


def test_leaving_early_cancels_everything() -> None:
    site = chain_site(latency=0.05)

    async def go() -> set[asyncio.Task[object]]:
        async with site.client() as client:
            async for _page in crawl([HOME], client=client, delay=0, concurrency=5):
                break  # aclose() runs the generator's finally block
        await asyncio.sleep(0.01)
        return asyncio.all_tasks() - {asyncio.current_task()}

    assert asyncio.run(go()) == set()  # no worker or robots task left behind


def test_crawl_to_file_streams_jsonl_and_log(tmp_path: Path) -> None:
    site = chain_site()
    out, log = tmp_path / "out" / "crawl.jsonl", tmp_path / "crawl.log"
    seen_progress: list[int] = []

    async def go():
        async with site.client() as client:
            return await crawl_to_file(
                [HOME],
                out,
                log,
                max_pages=10,
                concurrency=4,
                per_host=4,
                delay=0,
                client=client,
                on_progress=lambda s: seen_progress.append(s.pages),
                progress_every=0.01,
            )

    summary = asyncio.run(go(), debug=True)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == summary.pages == 10
    record = json.loads(lines[0])
    assert set(record) == {"id", "url", "title", "text", "fetched_at"}
    log_text = log.read_text(encoding="utf-8")
    assert "STATUS 200" in log_text and "ROBOTS" in log_text
    assert "SKIP disallowed by robots.txt" in log_text or summary.pages == 10
    assert summary.slow_callbacks == 0  # debug mode: the loop was never blocked
    assert seen_progress and seen_progress[-1] == 10


def test_findex_crawl_then_index_then_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = chain_site()
    monkeypatch.setattr(crawl_module, "make_client", lambda timeout: site.client())
    out, log, index = (
        tmp_path / "crawl.jsonl",
        tmp_path / "crawl.log",
        tmp_path / "c.bin",
    )
    result = runner.invoke(
        app,
        [
            "crawl",
            HOME,
            "--max-pages",
            "12",
            "--delay",
            "0",
            "--out",
            str(out),
            "--log",
            str(log),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Crawled" in result.stdout and log.exists()
    assert len(out.read_text(encoding="utf-8").splitlines()) == 12

    result = runner.invoke(app, ["index", str(out), "--out", str(index), "-w", "1"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["search", str(index), "text page", "--json"])
    assert result.exit_code == 0, result.output
    hits = [json.loads(line) for line in result.stdout.splitlines()]
    assert hits and hits[0]["title"].startswith("Page ")
    assert "text of page" in hits[0]["snippet"]


def test_findex_crawl_rejects_a_bad_seed() -> None:
    result = runner.invoke(app, ["crawl", "ftp://a.test/", "--quiet"])
    assert result.exit_code == 1
    assert "not an http(s) URL" in result.stderr
