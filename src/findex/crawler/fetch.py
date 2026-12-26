"""Lab 06, M1: one polite HTTP GET.

    result = await fetch(client, "https://example.org/page")

* The whole attempt runs under `asyncio.timeout`, so a server that never
  answers cannot hold a worker forever.
* 429, 5xx, timeouts and broken connections are retried, at most 3 attempts
  in total, waiting  min(cap, base * 2**attempt) + random jitter  between
  them (exponential backoff: 0.5 s, 1 s, 2 s, ... plus up to `base` seconds
  of jitter, so many clients do not retry in the same instant).
* A `Retry-After` header (seconds or an HTTP date) replaces the backoff: the
  server told us exactly how long to wait.
* Every other 4xx (404, 403, ...) is final: asking again gives the same answer.
* The result records status, bytes, elapsed time and the number of attempts.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.message import Message
from email.utils import parsedate_to_datetime

import httpx

log = logging.getLogger("findex.crawler.fetch")

CONTACT = "https://github.com/8635416studw/findex"
UA_TOKEN = "findex-crawler"  # the name robots.txt rules are matched against
USER_AGENT = f"{UA_TOKEN}/0.6 (student search-engine project; +{CONTACT})"

MAX_ATTEMPTS = 3
BACKOFF_BASE = 0.5  # seconds
BACKOFF_CAP = 10.0  # seconds
MAX_RETRY_AFTER = 30.0  # never wait longer than this for one retry
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

Sleep = Callable[[float], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class FetchResult:
    """What happened to one URL (after all retries)."""

    url: str
    status: int | None  # None: no HTTP answer at all (timeout, network error)
    content: bytes = b""
    content_type: str = ""
    location: str | None = None  # Location header of a redirect
    elapsed: float = 0.0  # seconds, all attempts and waits included
    attempts: int = 1
    error: str | None = None  # "timeout", "ConnectError", ... when status is None

    @property
    def ok(self) -> bool:
        return self.status is not None and 200 <= self.status < 300

    @property
    def is_redirect(self) -> bool:
        return self.status in REDIRECT_STATUSES and bool(self.location)

    @property
    def is_html(self) -> bool:
        return "html" in self.content_type.lower()

    @property
    def nbytes(self) -> int:
        return len(self.content)

    def text(self) -> str:
        """The body decoded with the charset from Content-Type (UTF-8 if none)."""
        header = Message()
        header["content-type"] = self.content_type or "text/plain"
        charset = header.get_content_charset() or "utf-8"
        try:
            return self.content.decode(charset, errors="replace")
        except LookupError:  # an unknown charset name
            return self.content.decode("utf-8", errors="replace")

    def describe(self) -> str:
        """Short status for logs: '200', '404', 'timeout'."""
        return str(self.status) if self.status is not None else str(self.error)


def should_retry(status: int) -> bool:
    """429 Too Many Requests and every 5xx are worth another try."""
    return status == 429 or 500 <= status <= 599


def backoff_delay(
    attempt: int,
    base: float = BACKOFF_BASE,
    cap: float = BACKOFF_CAP,
    rng: Callable[[], float] = random.random,
) -> float:
    """min(cap, base * 2**attempt) + jitter in [0, base)."""
    return min(cap, base * 2**attempt) + rng() * base


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    """Retry-After is either seconds ("120") or an HTTP date. None if unusable."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    now = now or datetime.now(UTC)
    return max(0.0, (when - now).total_seconds())


async def fetch(
    client: httpx.AsyncClient,
    url: str,
    *,
    timeout: float = 10.0,
    max_attempts: int = MAX_ATTEMPTS,
    base: float = BACKOFF_BASE,
    cap: float = BACKOFF_CAP,
    follow_redirects: bool = False,
    sleep: Sleep = asyncio.sleep,
    rng: Callable[[], float] = random.random,
) -> FetchResult:
    """GET `url` with a timeout and bounded, jittered retries.

    `sleep` and `rng` can be replaced in tests, so retry tests run instantly
    and check the exact waits.
    """
    start = time.perf_counter()
    result = FetchResult(url, None, error="not tried")
    for attempt in range(max_attempts):
        retry_after: float | None = None
        try:
            async with asyncio.timeout(timeout):
                response = await client.get(url, follow_redirects=follow_redirects)
        except (TimeoutError, httpx.TimeoutException):
            reason = "timeout"
            result = FetchResult(
                url,
                None,
                elapsed=time.perf_counter() - start,
                attempts=attempt + 1,
                error="timeout",
            )
        except httpx.TransportError as exc:  # refused, reset, DNS, ...
            reason = type(exc).__name__
            result = FetchResult(
                url,
                None,
                elapsed=time.perf_counter() - start,
                attempts=attempt + 1,
                error=reason,
            )
        else:
            result = FetchResult(
                url,
                response.status_code,
                response.content,
                response.headers.get("content-type", ""),
                response.headers.get("location"),
                time.perf_counter() - start,
                attempt + 1,
            )
            if not should_retry(response.status_code):
                return result
            reason = f"status {response.status_code}"
            retry_after = parse_retry_after(response.headers.get("retry-after"))

        if attempt == max_attempts - 1:
            break
        if retry_after is not None:
            delay, why = min(retry_after, MAX_RETRY_AFTER), "Retry-After"
        else:
            delay, why = backoff_delay(attempt, base, cap, rng), "backoff"
        log.info(
            "RETRY %s, attempt %d/%d, waiting %.2f s (%s) %s",
            reason,
            attempt + 1,
            max_attempts,
            delay,
            why,
            url,
        )
        await sleep(delay)
    return result
