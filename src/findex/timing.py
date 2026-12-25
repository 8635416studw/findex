"""Lab 03: the @timed decorator.

    @timed                          -> logs "search took 12.3 ms" at INFO
    @timed(level=logging.DEBUG)     -> same, at another log level

The second form is a decorator WITH arguments, so it needs one more level of
nesting: timed(level=...) returns the real decorator, which returns the wrapper.
functools.wraps copies __name__, __doc__ and friends from the wrapped function,
so help(search) and tracebacks still show "search", not "wrapper".
"""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable
from typing import Any

log = logging.getLogger("findex.timed")


def timed(func: Callable[..., Any] | None = None, *, level: int = logging.INFO) -> Any:
    def decorate(f: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(f)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                return f(*args, **kwargs)
            finally:  # log even if f raised
                ms = (time.perf_counter() - start) * 1000
                log.log(level, "%s took %.1f ms", f.__name__, ms)

        return wrapper

    if func is None:  # used as @timed(...)
        return decorate
    return decorate(func)  # used as @timed
