"""Lab 06, M2: the crawler.

    async for page in crawl(["https://docs.example.org/"], max_pages=200):
        ...

One thread, one event loop, many requests in flight:

    frontier (asyncio.Queue of URLs)
        |  `concurrency` worker tasks inside one TaskGroup take URLs from it
        v
    per-host semaphore + minimum delay  ->  global semaphore  ->  fetch()
        |
        v
    parse HTML -> new links (canonical, allowed domain, not seen) -> frontier
               -> Page(url, title, text, fetched_at) -> the caller

* `seen` holds every canonical URL ever queued, so no page is fetched twice.
* The per-host semaphore is taken BEFORE the global one, so a worker waiting
  for a busy host does not sit on a global slot that another host could use.
* Redirects are followed by the worker itself (at most `max_redirects`
  hops); a redirect back to an already seen URL is a loop and stops there.
* When `max_pages` pages are out, a stop event fires, the workers are
  cancelled and the TaskGroup exits; the generator then closes the client.
* Every URL gets one line in the "findex.crawler" log (crawl.log).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime

import httpx

from findex.crawler.fetch import USER_AGENT, FetchResult, fetch
from findex.crawler.html import ParsedPage, parse_html
from findex.crawler.robots import RobotsCache
from findex.crawler.urls import (
    canonicalize,
    domain_allowed,
    host_key,
    without_fragment,
)

log = logging.getLogger("findex.crawler")

MAX_CRAWL_DELAY = 30.0  # seconds; a robots.txt Crawl-delay above this is capped
PARSE_IN_THREAD_BYTES = 512_000  # bigger pages are parsed off the event loop


@dataclass(frozen=True, slots=True)
class Page:
    url: str
    title: str
    text: str
    fetched_at: str  # ISO 8601, UTC

    def to_json(self) -> str:
        """One JSON line; `id` + `text` is what iter_documents (lab 01) reads."""
        record = {
            "id": self.url,
            "url": self.url,
            "title": self.title,
            "text": self.text,
            "fetched_at": self.fetched_at,
        }
        return json.dumps(record, ensure_ascii=False)


@dataclass(slots=True)
class CrawlStats:
    """Live counters, read by the progress display while the crawl runs."""

    started: float = field(default_factory=time.perf_counter)
    pages: int = 0  # pages handed to the caller
    fetched: int = 0  # HTTP requests finished (any status)
    errors: int = 0  # 4xx/5xx after retries, timeouts, redirect loops
    retries: int = 0
    in_flight: int = 0  # requests waiting for an answer right now
    queued: int = 0  # URLs waiting in the frontier
    robots_blocked: int = 0
    bytes: int = 0

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    @property
    def pages_per_second(self) -> float:
        return self.pages / self.elapsed if self.elapsed > 0 else 0.0


class _Host:
    """Politeness state of one host: a semaphore and the next allowed start."""

    def __init__(self, per_host: int, delay: float) -> None:
        self.semaphore = asyncio.Semaphore(per_host)
        self.delay = delay
        self.lock = asyncio.Lock()
        self.next_start = 0.0

    async def wait_turn(self) -> None:
        """Space request STARTS to this host at least `delay` seconds apart."""
        loop = asyncio.get_running_loop()
        async with self.lock:
            now = loop.time()
            start = max(now, self.next_start)
            self.next_start = start + self.delay
        if start > now:
            await asyncio.sleep(start - now)


def make_client(timeout: float = 10.0) -> httpx.AsyncClient:
    """One shared client: it keeps connections open and reuses them."""
    return httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=False,  # the crawler checks every hop itself
        timeout=httpx.Timeout(timeout),
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
    )


class Crawler:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        max_pages: int,
        concurrency: int,
        per_host: int,
        allowed_domains: frozenset[str],
        delay: float,
        timeout: float,
        max_redirects: int,
        stats: CrawlStats,
        respect_robots: bool = True,
    ) -> None:
        if max_pages < 1 or concurrency < 1 or per_host < 1:
            raise ValueError("max_pages, concurrency and per_host must be >= 1")
        self.client = client
        self.max_pages = max_pages
        self.concurrency = concurrency
        self.per_host = per_host
        self.allowed = allowed_domains
        self.delay = delay
        self.timeout = timeout
        self.max_redirects = max_redirects
        self.stats = stats
        self.respect_robots = respect_robots
        self.robots = RobotsCache(client, timeout=timeout)
        self.frontier: asyncio.Queue[str] = asyncio.Queue()
        self.seen: set[str] = set()
        self.global_slots = asyncio.Semaphore(concurrency)
        self.hosts: dict[str, _Host] = {}
        self.stop = asyncio.Event()
        self.out: asyncio.Queue[Page | None] = asyncio.Queue()
        # a runaway site (calendars, endless pages) must not fill the memory
        self.max_seen = max(10_000, max_pages * 50)

    # ---------------- frontier ----------------

    def enqueue(self, url: str) -> bool:
        if url in self.seen or len(self.seen) >= self.max_seen:
            return False
        if not domain_allowed(url, self.allowed):
            return False
        self.seen.add(url)
        self.frontier.put_nowait(url)
        self.stats.queued = self.frontier.qsize()
        return True

    async def run(self, seeds: Iterable[str]) -> None:
        for seed in seeds:
            url = canonicalize(seed)
            if url is not None:
                self.enqueue(url)
        if self.frontier.empty():
            log.warning("SKIP no allowed seed URL")
            return
        async with asyncio.TaskGroup() as tg:
            workers = [
                tg.create_task(self.worker(), name=f"crawl-worker-{i}")
                for i in range(self.concurrency)
            ]
            all_done = asyncio.ensure_future(self.frontier.join())
            stopped = asyncio.ensure_future(self.stop.wait())
            try:
                await asyncio.wait(
                    {all_done, stopped}, return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                all_done.cancel()
                stopped.cancel()
                for worker in workers:  # cancelling is the clean stop
                    worker.cancel()

    async def worker(self) -> None:
        while True:
            url = await self.frontier.get()
            try:
                if not self.stop.is_set():
                    await self.process(url)
            except Exception:
                # one broken page must not end the crawl. Only Exception:
                # CancelledError is a BaseException and must pass through,
                # or cancelling the workers would not stop them
                self.stats.errors += 1
                log.exception("ERROR crashed while crawling %s", url)
            finally:
                self.frontier.task_done()
                self.stats.queued = self.frontier.qsize()

    # ---------------- one URL ----------------

    async def host(self, url: str) -> _Host:
        key = host_key(url)
        state = self.hosts.get(key)
        if state is None:
            delay = self.delay
            if self.respect_robots:
                wanted = await self.robots.crawl_delay(url)
                if wanted is not None:
                    delay = max(delay, min(wanted, MAX_CRAWL_DELAY))
            state = self.hosts.setdefault(key, _Host(self.per_host, delay))
        return state

    async def polite_fetch(self, url: str) -> FetchResult:
        host = await self.host(url)
        async with host.semaphore:  # per host first ...
            async with self.global_slots:  # ... then one of the global slots
                await host.wait_turn()
                self.stats.in_flight += 1
                try:
                    return await fetch(self.client, url, timeout=self.timeout)
                finally:
                    self.stats.in_flight -= 1

    def record(self, result: FetchResult) -> None:
        self.stats.fetched += 1
        self.stats.retries += result.attempts - 1
        self.stats.bytes += result.nbytes
        level = logging.INFO
        if result.status is None or result.status >= 400:
            self.stats.errors += 1
            level = logging.WARNING
        word = "STATUS" if result.status is not None else "ERROR"
        log.log(
            level,
            "%s %s bytes=%d ms=%d attempts=%d %s",
            word,
            result.describe(),
            result.nbytes,
            round(result.elapsed * 1000),
            result.attempts,
            result.url,
        )

    async def process(self, url: str) -> None:
        key = url  # canonical form: the name of the page in `seen` and output
        target = url  # the exact address to request
        result: FetchResult | None = None
        for _hop in range(self.max_redirects + 1):
            if not domain_allowed(target, self.allowed):
                log.info("SKIP outside allowed domains %s", target)
                return
            if self.respect_robots and not await self.robots.allowed(target):
                self.stats.robots_blocked += 1
                log.info("SKIP disallowed by robots.txt %s", target)
                return
            result = await self.polite_fetch(target)
            self.record(result)
            if not result.is_redirect or result.location is None:
                break
            nxt = without_fragment(result.location, base=target)
            nxt_key = canonicalize(nxt)
            if nxt_key is None:
                log.info("SKIP redirect to a non-http URL %s -> %s", target, nxt)
                return
            if nxt_key != key:
                if nxt_key in self.seen:
                    log.warning(
                        "SKIP redirect loop: %s -> %s (already seen)", target, nxt
                    )
                    return
                self.seen.add(nxt_key)
            log.info("REDIRECT %s %s -> %s", result.status, target, nxt)
            key, target = nxt_key, nxt
        else:
            self.stats.errors += 1
            log.warning("ERROR too many redirects (%d) %s", self.max_redirects, url)
            return

        if not result.ok or not result.is_html:
            return
        if result.nbytes > PARSE_IN_THREAD_BYTES:
            parsed = await asyncio.to_thread(parse_html, result.text())
        else:
            parsed = parse_html(result.text())
        self.follow_links(parsed, target)
        if parsed.noindex:
            log.info("SKIP meta robots noindex %s", key)
            return
        fetched_at = datetime.now(UTC).isoformat(timespec="seconds")
        await self.emit(Page(key, parsed.title or key, parsed.text, fetched_at))

    def follow_links(self, parsed: ParsedPage, page_url: str) -> None:
        if parsed.nofollow:
            return
        base = without_fragment(parsed.base, page_url) if parsed.base else page_url
        for href in parsed.links:
            link = canonicalize(href, base)
            if link is not None:
                self.enqueue(link)

    async def emit(self, page: Page) -> None:
        if self.stats.pages >= self.max_pages:
            return  # finished while this page was in flight
        self.stats.pages += 1
        await self.out.put(page)
        if self.stats.pages >= self.max_pages:
            self.stop.set()


async def crawl(
    seeds: Iterable[str],
    *,
    max_pages: int = 500,
    concurrency: int = 10,
    per_host: int = 2,
    allowed_domains: Iterable[str] | None = None,
    delay: float = 0.25,
    timeout: float = 10.0,
    max_redirects: int = 5,
    client: httpx.AsyncClient | None = None,
    stats: CrawlStats | None = None,
    respect_robots: bool = True,
) -> AsyncIterator[Page]:
    """Yield pages as they arrive (an async generator).

    allowed_domains: hosts that may be visited (and their subdomains);
    default: the hosts of the seed URLs.
    """
    seeds = list(seeds)
    if allowed_domains is None:
        canonical = (canonicalize(s) for s in seeds)
        allowed = frozenset(
            host_key(c).rsplit(":", 1)[0] for c in canonical if c is not None
        )
    else:
        allowed = frozenset(d.lower().strip() for d in allowed_domains)
    own_client = client is None
    http = client if client is not None else make_client(timeout)
    crawler = Crawler(
        http,
        max_pages=max_pages,
        concurrency=concurrency,
        per_host=per_host,
        allowed_domains=allowed,
        delay=delay,
        timeout=timeout,
        max_redirects=max_redirects,
        stats=stats if stats is not None else CrawlStats(),
        respect_robots=respect_robots,
    )

    async def runner() -> None:
        try:
            await crawler.run(seeds)
        finally:
            crawler.out.put_nowait(None)  # tells the generator to finish

    # The TaskGroup lives in its own task, not in this generator: a `yield`
    # inside a TaskGroup would hand control to the caller in the middle of
    # the group, and the caller could leave without the group noticing.
    task = asyncio.create_task(runner(), name="findex-crawl")
    try:
        while (page := await crawler.out.get()) is not None:
            yield page
        await task  # re-raises anything the crawl itself failed with
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise  # we are being cancelled ourselves: pass it on
        crawler.robots.close()
        if own_client:
            with contextlib.suppress(Exception):
                await http.aclose()
