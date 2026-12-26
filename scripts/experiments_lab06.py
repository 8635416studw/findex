"""Lab 06 "prove it" experiments with asyncio.

    uv run python scripts/experiments_lab06.py --mirror http://127.0.0.1:PORT/ \
        --out docs/lab06/experiments.json

1. Calling an async function runs nothing: it returns a coroutine object
   (like calling a generator function in lab 01 returns a generator).
2. Three asyncio.sleep(1): one after another, in a TaskGroup, and in a
   TaskGroup with time.sleep instead.
3. A TaskGroup where one task fails after 0.1 s and the other would sleep
   10 s: how long the block takes, the exception type, `except*`.
4. 30 requests: a new httpx.AsyncClient per request vs one shared client.
5. asyncio debug mode while a coroutine calls time.sleep(0.5).
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import logging
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx


async def answer() -> int:
    return 42


def numbers() -> Iterator[int]:
    yield 1


def coroutine_object() -> dict[str, Any]:
    coro = answer()
    kind = type(coro).__name__
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        del coro  # never awaited
        gc.collect()
    gen = numbers()
    return {
        "calling_answer_returns": kind,
        "warning": str(caught[0].message) if caught else "",
        "asyncio_run_returns": asyncio.run(answer()),
        "calling_generator_function_returns": type(gen).__name__,
    }


async def three_sleeps() -> dict[str, float]:
    t0 = time.perf_counter()
    for _ in range(3):
        await asyncio.sleep(1)
    sequential = time.perf_counter() - t0

    t0 = time.perf_counter()
    async with asyncio.TaskGroup() as tg:
        for _ in range(3):
            tg.create_task(asyncio.sleep(1))
    together = time.perf_counter() - t0

    async def blocking() -> None:
        time.sleep(1)  # noqa: ASYNC251 - blocking ON PURPOSE for the experiment

    t0 = time.perf_counter()
    async with asyncio.TaskGroup() as tg:
        for _ in range(3):
            tg.create_task(blocking())
    blocked = time.perf_counter() - t0
    return {
        "sequential_s": sequential,
        "taskgroup_s": together,
        "taskgroup_time_sleep_s": blocked,
    }


async def failing_group() -> dict[str, Any]:
    async def fail_soon() -> None:
        await asyncio.sleep(0.1)
        raise ValueError("broken page")

    t0 = time.perf_counter()
    caught: dict[str, Any] = {}
    try:
        async with asyncio.TaskGroup() as tg:
            tg.create_task(fail_soon())
            tg.create_task(asyncio.sleep(10))
    except* ValueError as group:
        caught = {
            "type": type(group).__name__,
            "inner": [f"{type(e).__name__}: {e}" for e in group.exceptions],
        }
    caught["seconds"] = time.perf_counter() - t0
    return caught


async def clients(mirror: str) -> dict[str, float]:
    async with httpx.AsyncClient() as probe:
        home = await probe.get(mirror)
    links = [
        part.split('"')[0]
        for part in home.text.split('href="')[1:]
        if part.startswith("http") and "#" not in part.split('"')[0]
    ]
    urls = (links * 30)[:30] if links else [mirror] * 30

    t0 = time.perf_counter()
    for url in urls:
        async with httpx.AsyncClient() as client:  # new connection every time
            await client.get(url)
    fresh = time.perf_counter() - t0

    t0 = time.perf_counter()
    async with httpx.AsyncClient() as client:  # connections kept and reused
        for url in urls:
            await client.get(url)
    shared = time.perf_counter() - t0
    return {"urls": len(urls), "new_client_each_s": fresh, "shared_client_s": shared}


class _Catch(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def debug_mode() -> dict[str, Any]:
    async def sleepy() -> None:
        time.sleep(0.5)  # noqa: ASYNC251 - blocking ON PURPOSE

    async def main() -> None:
        await asyncio.create_task(sleepy(), name="sleepy")

    catch = _Catch()
    logger = logging.getLogger("asyncio")
    logger.addHandler(catch)
    try:
        asyncio.run(main(), debug=True)
    finally:
        logger.removeHandler(catch)
    slow = [m for m in catch.messages if "took" in m]
    return {"warnings": slow[:3]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mirror", required=True, help="home URL of the mirror")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    result: dict[str, Any] = {}
    print("  experiment 1: coroutine objects", flush=True)
    result["coroutine"] = coroutine_object()
    print("  experiment 2: three sleeps (about 5 s)", flush=True)
    result["sleeps"] = asyncio.run(three_sleeps())
    print("  experiment 3: a failing TaskGroup", flush=True)
    result["taskgroup"] = asyncio.run(failing_group())
    print("  experiment 4: new client vs shared client", flush=True)
    result["clients"] = asyncio.run(clients(args.mirror))
    print("  experiment 5: debug mode", flush=True)
    result["debug"] = debug_mode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    s = result["sleeps"]
    print(
        f"  sleeps: {s['sequential_s']:.2f} s / {s['taskgroup_s']:.2f} s / "
        f"{s['taskgroup_time_sleep_s']:.2f} s; failing group took "
        f"{result['taskgroup']['seconds']:.2f} s"
    )


if __name__ == "__main__":
    main()
