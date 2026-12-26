"""Lab 06, M1: robots.txt, fetched once per host and cached.

    robots = RobotsCache(client)
    if await robots.allowed(url): ...

What an unusual robots.txt answer means (RFC 9309, section 2.3.1):

* 2xx          -> parse the rules
* 4xx          -> there are no rules: everything is allowed
* 5xx, timeout -> the server is in trouble: treat the host as fully
                  disallowed and leave it alone

Twenty workers that hit a new host at the same moment share ONE request:
the first one starts a task, the others await the same task.
"""

from __future__ import annotations

import asyncio
import logging
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from findex.crawler.fetch import MAX_ATTEMPTS, UA_TOKEN, fetch

log = logging.getLogger("findex.crawler.robots")

ALLOW_ALL: list[str] = []
DISALLOW_ALL = ["User-agent: *", "Disallow: /"]


def origin(url: str) -> str:
    """scheme://host[:port], the unit robots.txt applies to."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


class RobotsCache:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        user_agent: str = UA_TOKEN,
        timeout: float = 10.0,
        attempts: int = MAX_ATTEMPTS,
    ) -> None:
        self._client = client
        self._attempts = attempts
        self._user_agent = user_agent
        self._timeout = timeout
        self._tasks: dict[str, asyncio.Task[RobotFileParser]] = {}

    async def _load(self, site: str) -> RobotFileParser:
        url = f"{site}/robots.txt"
        result = await fetch(
            self._client,
            url,
            timeout=self._timeout,
            max_attempts=self._attempts,
            follow_redirects=True,
        )
        parser = RobotFileParser(url)
        if result.ok:
            parser.parse(result.text().splitlines())
            verdict = "rules loaded"
        elif result.status is not None and 400 <= result.status < 500:
            parser.parse(ALLOW_ALL)
            verdict = "no robots.txt, everything allowed"
        else:
            parser.parse(DISALLOW_ALL)
            verdict = "unreachable, host disallowed"
        log.info("ROBOTS %s %s: %s", result.describe(), url, verdict)
        return parser

    async def parser(self, url: str) -> RobotFileParser:
        site = origin(url)
        task = self._tasks.get(site)
        if task is None:
            task = asyncio.create_task(self._load(site), name=f"robots {site}")
            self._tasks[site] = task
        # shield: if THIS caller is cancelled, the shared download goes on
        # for the other workers that wait for the same host
        return await asyncio.shield(task)

    async def allowed(self, url: str) -> bool:
        return (await self.parser(url)).can_fetch(self._user_agent, url)

    async def crawl_delay(self, url: str) -> float | None:
        delay = (await self.parser(url)).crawl_delay(self._user_agent)
        return None if delay is None else float(delay)

    def close(self) -> None:
        """Cancel downloads still running (at the end of a crawl)."""
        for task in self._tasks.values():
            if not task.done():
                task.cancel()
