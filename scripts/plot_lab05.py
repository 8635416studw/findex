"""Lab 05: speedup-vs-workers plot from docs/lab05/results.json.

    uv run --no-project --python 3.13 --with matplotlib python scripts/plot_lab05.py

matplotlib is not a dependency of findex, so uv brings it in just for this
one run (--with) in a throwaway environment.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # no window, just a file
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "docs" / "lab05" / "results.json"
PNG = ROOT / "docs" / "lab05" / "speedup.png"

SERIES = [
    ("gil", "threads", "threads (GIL)", "tab:orange", "o"),
    ("gil", "processes", "processes (GIL)", "tab:blue", "s"),
    ("ft", "threads", "threads (3.13t, no GIL)", "tab:green", "^"),
]


def median_wall(config: dict[str, Any]) -> float:
    return statistics.median(r["wall_s"] for r in config["runs"])


def main() -> None:
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    configs: dict[str, Any] = data["configs"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))

    all_workers: set[int] = set()
    for build, executor, label, color, marker in SERIES:
        base = configs.get(f"{build}:serial:1")
        points = sorted(
            (c["workers"], median_wall(c))
            for c in configs.values()
            if c["build"] == build and c["executor"] == executor and c["runs"]
        )
        if base is None or not base["runs"] or not points:
            continue
        serial = median_wall(base)
        xs = [w for w, _ in points]
        all_workers.update(xs)
        left.plot(
            xs, [serial / t for _, t in points], marker=marker, color=color, label=label
        )

    if all_workers:
        top = max(all_workers)
        left.plot([1, top], [1, top], "--", color="gray", label="ideal (linear)")
        left.set_xticks(sorted(all_workers))
    left.set_title("Building the index (CPU-bound)")
    left.set_xlabel("workers")
    left.set_ylabel("speedup vs serial (same interpreter)")
    left.grid(alpha=0.3)
    left.legend()

    io = data.get("io")
    if io:
        runs = {int(w): statistics.median(t) for w, t in io["runs"].items()}
        xs = sorted(runs)
        right.plot(
            xs,
            [runs[1] / runs[w] for w in xs],
            marker="o",
            color="tab:orange",
            label="threads (GIL)",
        )
        right.plot([1, xs[-1]], [1, xs[-1]], "--", color="gray", label="ideal (linear)")
        right.set_xticks(xs)
        right.legend()
    right.set_title(f"Reading {io['files']:,} files (I/O-bound)" if io else "I/O")
    right.set_xlabel("threads")
    right.set_ylabel("speedup vs 1 thread")
    right.grid(alpha=0.3)

    cpu = data.get("machine", {}).get("cpu", "")
    fig.suptitle(f"findex lab 05 - {cpu}")
    fig.tight_layout()
    PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG, dpi=110)
    print(f"saved {PNG}")


if __name__ == "__main__":
    main()
