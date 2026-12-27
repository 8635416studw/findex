"""Lab 08: the "prove it to yourself" experiments, all at once.

    python scripts/experiments_lab08.py

1. sum(x*x) in Python and in NumPy, for a million numbers and for a hundred
2. broadcasting (5, 1) * (1, 3)
3. a + b: two lists of floats in a loop, two arrays in one expression
4. the ten best of a million: sort everything, or only find them
5. cosine similarity of three sentences

Writes docs/lab08/experiments.json. (The other two experiments of the lab, the
top functions of cProfile and the widest bar of py-spy, are in before.json.)
"""

from __future__ import annotations

import json
import timeit
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from findex.semantic.model import Embedder, download

OUT = Path("docs/lab08/experiments.json")
SENTENCES = (
    "the cat sat on the mat",
    "a feline rested on the rug",
    "the stock market fell",
)


def best_us(work: Callable[[], object]) -> float:
    """Microseconds per call: the best of five rounds, like %timeit."""
    timer = timeit.Timer(work)
    number, _ = timer.autorange()
    return min(timer.repeat(5, number)) / number * 1e6


def squares() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for n in (10**6, 10**2):
        python = best_us(lambda n=n: sum(x * x for x in range(n)))
        numpy = best_us(lambda n=n: (np.arange(n) ** 2).sum())
        out[str(n)] = {"python_us": python, "numpy_us": numpy, "ratio": python / numpy}
    return out


def broadcasting() -> dict[str, Any]:
    column = np.arange(5)[:, None]
    row = np.arange(3)[None, :]
    table = column * row
    return {
        "shapes": [list(column.shape), list(row.shape), list(table.shape)],
        "table": table.tolist(),
        "bytes": [column.nbytes, row.nbytes, table.nbytes],
    }


def addition() -> dict[str, Any]:
    n = 10**6
    a, b = np.random.default_rng(1).random((2, n))
    x, y = a.tolist(), b.tolist()
    loop = best_us(lambda: [p + q for p, q in zip(x, y, strict=True)])
    array = best_us(lambda: a + b)
    return {"loop_ns": loop / n * 1000, "array_ns": array / n * 1000}


def ten_best() -> dict[str, Any]:
    scores = np.random.default_rng(2).random(10**6)
    everything = best_us(lambda: np.argsort(scores)[-10:])
    partition = best_us(lambda: np.argpartition(scores, -10)[-10:])
    same = set(np.argsort(scores)[-10:]) == set(np.argpartition(scores, -10)[-10:])
    return {
        "argsort_ms": everything / 1000,
        "argpartition_ms": partition / 1000,
        "same_ten": same,
    }


def cosines() -> dict[str, Any]:
    embedder = Embedder(download())
    vectors = np.array([embedder.embed_text(text) for text in SENTENCES])
    return {"sentences": SENTENCES, "cosine": (vectors @ vectors.T).tolist()}


def main() -> None:
    square, broadcast, add = squares(), broadcasting(), addition()
    best, cosine = ten_best(), cosines()
    report = {
        "squares": square,
        "broadcasting": broadcast,
        "addition": add,
        "ten_best": best,
        "cosines": cosine,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for n, result in square.items():
        print(f"  sum of {n} squares: {result['ratio']:.1f}x faster in NumPy")
    column, row, table = broadcast["shapes"]
    print(f"  shapes: {column} * {row} = {table}")
    print(f"  one addition: {add['loop_ns']:.1f} ns, {add['array_ns']:.1f} ns in NumPy")
    print(
        f"  ten best of a million: {best['argsort_ms']:.1f} ms sorted, "
        f"{best['argpartition_ms']:.1f} ms with argpartition"
    )
    first, second, _ = cosine["cosine"]
    print(
        f"  cat and feline {first[1]:.2f}, cat and stock market {first[2]:.2f}, ",
        end="",
    )
    print(f"feline and stock market {second[2]:.2f}")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
