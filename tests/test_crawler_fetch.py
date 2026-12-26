"""Lab 06, M1: fetch() and RobotsCache, with httpx.MockTransport (no network).

`sleep` is replaced by a recorder, so retry tests run instantly and check
the exact waits; `rng` returns 0, so the jitter is 0.
"""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime

import httpx
import pytest

from findex.crawler.fetch import (
    USER_AGENT,
    backoff_delay,
    fetch,
    parse_retry_after,
    should_retry,
)
from findex.crawler.robots import RobotsCache

Handler = Callable[[httpx.Request], httpx.Response]


def run_fetch(handler: Handler, url: str = "http://site.test/a", **kwargs: object):
    waits: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        waits.append(seconds)

    async def go():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            transport=transport, headers={"User-Agent": USER_AGENT}
        ) as client:
            return await fetch(client, url, sleep=fake_sleep, rng=lambda: 0.0, **kwargs)

    return asyncio.run(go()), waits


def sequence(*responses: httpx.Response) -> tuple[Handler, list[httpx.Request]]:
    """A handler that answers with the given responses, one per request."""
    seen: list[httpx.Request] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return handler, seen


def test_success_records_status_bytes_and_time() -> None:
    handler, seen = sequence(
        httpx.Response(200, text="<p>hi</p>", headers={"content-type": "text/html"})
    )
    result, waits = run_fetch(handler)
    assert result.ok and result.status == 200
    assert result.nbytes == len(b"<p>hi</p>") and result.text() == "<p>hi</p>"
    assert result.is_html and result.attempts == 1 and result.elapsed >= 0
    assert waits == []
    assert seen[0].headers["user-agent"] == USER_AGENT
    assert "+https://" in USER_AGENT  # a contact address


def test_5xx_is_retried_with_exponential_backoff() -> None:
    handler, seen = sequence(
        httpx.Response(503), httpx.Response(502), httpx.Response(200, text="ok")
    )
    result, waits = run_fetch(handler)
    assert result.status == 200 and result.attempts == 3
    assert waits == [0.5, 1.0]  # base * 2**0, base * 2**1 (jitter 0)
    assert len(seen) == 3


def test_gives_up_after_three_attempts() -> None:
    handler, seen = sequence(httpx.Response(500))
    result, waits = run_fetch(handler)
    assert result.status == 500 and result.attempts == 3 and not result.ok
    assert len(seen) == 3 and len(waits) == 2


def test_retry_after_seconds_replaces_the_backoff() -> None:
    handler, _ = sequence(
        httpx.Response(429, headers={"Retry-After": "2"}), httpx.Response(200)
    )
    result, waits = run_fetch(handler)
    assert result.status == 200 and waits == [2.0]


def test_retry_after_is_capped() -> None:
    handler, _ = sequence(
        httpx.Response(429, headers={"Retry-After": "3600"}), httpx.Response(200)
    )
    _, waits = run_fetch(handler)
    assert waits == [30.0]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 410])
def test_other_4xx_are_not_retried(status: int) -> None:
    handler, seen = sequence(httpx.Response(status))
    result, waits = run_fetch(handler)
    assert result.status == status and result.attempts == 1
    assert len(seen) == 1 and waits == []


def test_redirect_is_returned_not_followed() -> None:
    handler, _ = sequence(httpx.Response(301, headers={"Location": "/b"}))
    result, _ = run_fetch(handler)
    assert result.is_redirect and result.location == "/b"


def test_timeout_is_retried_and_reported() -> None:
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200)

    result, waits = run_fetch(slow, timeout=0.05)  # type: ignore[arg-type]
    assert result.status is None and result.error == "timeout"
    assert result.attempts == 3 and waits == [0.5, 1.0]


def test_connection_errors_are_retried() -> None:
    calls: list[int] = []

    def flaky(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200)

    result, waits = run_fetch(flaky)
    assert result.status == 200 and result.attempts == 2 and waits == [0.5]


def test_backoff_formula() -> None:
    assert backoff_delay(0, rng=lambda: 0.0) == 0.5
    assert backoff_delay(3, rng=lambda: 0.0) == 4.0
    assert backoff_delay(10, rng=lambda: 0.0) == 10.0  # the cap
    assert 1.0 <= backoff_delay(1) < 1.5  # jitter in [0, base)


def test_parse_retry_after() -> None:
    now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
    assert parse_retry_after("7") == 7.0
    assert parse_retry_after("Fri, 25 Dec 2026 12:00:05 GMT", now) == 5.0
    assert parse_retry_after("Fri, 25 Dec 2026 11:00:00 GMT", now) == 0.0
    assert parse_retry_after("soon") is None
    assert parse_retry_after(None) is None


def test_which_statuses_are_retried() -> None:
    assert should_retry(429) and should_retry(500) and should_retry(599)
    assert not should_retry(404) and not should_retry(200)


# ---------------- RobotsCache ----------------

ROBOTS = "User-agent: *\nDisallow: /private/\nCrawl-delay: 2\n"


def robots_site(status: int = 200, body: str = ROBOTS):
    hits: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        hits.append(str(request.url))
        await asyncio.sleep(0.01)  # let other workers ask in the meantime
        return httpx.Response(status, text=body)

    return handler, hits


def test_robots_rules_and_one_download_per_host() -> None:
    handler, hits = robots_site()

    async def go() -> list[bool]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            robots = RobotsCache(c)
            urls = ["http://a.test/x", "http://a.test/private/y"] * 10
            answers = await asyncio.gather(*(robots.allowed(u) for u in urls))
            assert await robots.crawl_delay("http://a.test/") == 2.0
            await robots.allowed("http://b.test/private/z")
            return answers[:2]

    assert asyncio.run(go()) == [True, False]
    assert hits.count("http://a.test/robots.txt") == 1  # 20 questions, 1 request
    assert hits.count("http://b.test/robots.txt") == 1  # each host separately


def test_missing_robots_allows_everything() -> None:
    handler, _ = robots_site(404, "not found")

    async def go() -> bool:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await RobotsCache(c).allowed("http://a.test/private/x")

    assert asyncio.run(go()) is True


def test_broken_robots_disallows_the_host() -> None:
    handler, _ = robots_site(503, "down")

    async def go() -> bool:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await RobotsCache(c, attempts=1).allowed("http://a.test/")

    assert asyncio.run(go()) is False
