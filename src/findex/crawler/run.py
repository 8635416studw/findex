"""Lab 06, M3: crawl into a JSONL file (used by `findex crawl` and the benchmark).

* Pages are written as they arrive, one JSON line each, and flushed: the
  file grows during the crawl and no list of pages is kept in memory.
* Every URL's status goes to the log file (crawl.log).
* With asyncio debug mode on, a slow callback (a coroutine that held the
  event loop for more than 0.1 s, i.e. something blocked it) is logged by
  asyncio as "Executing ... took N seconds"; we count those lines.
* Indexing is NOT done here: `findex index` runs afterwards, outside the
  event loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import httpx

from findex.crawler.crawl import CrawlStats, crawl

LOG_FORMAT = "%(asctime)s %(message)s"


@dataclass(frozen=True, slots=True)
class CrawlSummary:
    pages: int
    fetched: int
    errors: int
    retries: int
    robots_blocked: int
    bytes: int
    wall_s: float
    slow_callbacks: int  # asyncio debug warnings: times the loop was blocked

    @property
    def pages_per_second(self) -> float:
        return self.pages / self.wall_s if self.wall_s > 0 else 0.0


class _SlowCallbacks(logging.Handler):
    """Counts asyncio's "Executing <Task ...> took 0.123 seconds" warnings."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.count = 0
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if "took" in message and "seconds" in message:
            self.count += 1
            self.messages.append(message)


async def crawl_to_file(
    seeds: Iterable[str],
    out: Path,
    log_path: Path | None,
    *,
    max_pages: int = 500,
    concurrency: int = 10,
    per_host: int = 2,
    delay: float = 0.25,
    timeout: float = 10.0,
    allowed_domains: Iterable[str] | None = None,
    on_progress: Callable[[CrawlStats], None] | None = None,
    progress_every: float = 0.25,
    client: httpx.AsyncClient | None = None,
) -> CrawlSummary:
    crawler_log = logging.getLogger("findex.crawler")
    file_handler: logging.FileHandler | None = None
    old_level = crawler_log.level
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
        crawler_log.addHandler(file_handler)
        crawler_log.setLevel(logging.INFO)
    slow = _SlowCallbacks()
    logging.getLogger("asyncio").addHandler(slow)

    stats = CrawlStats()

    async def report() -> None:
        assert on_progress is not None
        while True:
            on_progress(stats)
            await asyncio.sleep(progress_every)

    ticker = asyncio.create_task(report()) if on_progress is not None else None
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with out.open("w", encoding="utf-8") as f:
            async for page in crawl(
                seeds,
                max_pages=max_pages,
                concurrency=concurrency,
                per_host=per_host,
                allowed_domains=allowed_domains,
                delay=delay,
                timeout=timeout,
                client=client,
                stats=stats,
            ):
                # a few hundred bytes into an OS buffer: microseconds, so it
                # does not block the loop in any way that matters
                f.write(page.to_json() + "\n")
                f.flush()
    finally:
        if ticker is not None:
            ticker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await ticker
        if on_progress is not None:
            on_progress(stats)
        logging.getLogger("asyncio").removeHandler(slow)
        if file_handler is not None:
            crawler_log.removeHandler(file_handler)
            crawler_log.setLevel(old_level)
            file_handler.close()
    return CrawlSummary(
        pages=stats.pages,
        fetched=stats.fetched,
        errors=stats.errors,
        retries=stats.retries,
        robots_blocked=stats.robots_blocked,
        bytes=stats.bytes,
        wall_s=stats.elapsed,
        slow_callbacks=slow.count,
    )
