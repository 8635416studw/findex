"""Lab 03/04: the @timed decorator.

    @timed                          -> logs "search took 12.3 ms" at INFO
    @timed(level=logging.DEBUG)     -> same, at another log level

The second form is a decorator WITH arguments, so it needs one more level of
nesting: timed(level=...) returns the real decorator, which returns the wrapper.
functools.wraps copies __name__, __doc__ and friends from the wrapped function,
so help(search) and tracebacks still show "search", not "wrapper".

Typing (lab 04): PEP 695 generics with a ParamSpec. `**P` stands for "all the
parameters of the wrapped function" and `R` for its return type, so pyright
knows that the decorated function takes exactly the same arguments and returns
the same type as the original one.
"""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable
from typing import overload

log = logging.getLogger("findex.timed")


@overload
def timed[**P, R](func: Callable[P, R], /) -> Callable[P, R]: ...
@overload
def timed[**P, R](
    *, level: int = logging.INFO
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def timed[**P, R](
    func: Callable[P, R] | None = None, /, *, level: int = logging.INFO
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    def decorate(f: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(f)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            start = time.perf_counter()
            try:
                return f(*args, **kwargs)
            finally:  # log even if f raised
                ms = (time.perf_counter() - start) * 1000
                log.log(level, "%s took %.1f ms", getattr(f, "__name__", "call"), ms)

        return wrapper

    if func is None:  # used as @timed(...)
        return decorate
    return decorate(func)  # used as @timed
