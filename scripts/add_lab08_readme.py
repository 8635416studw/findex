"""Fill in the numbers: README.md and the Lab 08 section of docs/lab-reports.md.

    uv run python scripts/add_lab08_readme.py
    uv run python scripts/add_lab08_readme.py --video https://youtu.be/...

The text of the README is written by hand. This script only replaces what stands
between markers like <!-- SPEED:START --> and <!-- SPEED:END -->, always from the
measurements in docs/lab08/, so it can run again at any time. The link to the video
is kept there too.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import lab08_report as report

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
REPORTS = ROOT / "docs" / "lab-reports.md"

Json = dict[str, Any]


def fill(text: str, name: str, lines: list[str]) -> str:
    start, end = f"<!-- {name}:START -->", f"<!-- {name}:END -->"
    if start not in text or end not in text:
        raise SystemExit(f"no {name} markers: README.md or docs/lab-reports.md?")
    head, rest = text.split(start, 1)
    block = "\n".join([start, *lines, end])
    return head + block + rest.split(end, 1)[1]


# ---------------- first screen ----------------


def live(url: str) -> list[str]:
    return [
        f"**Try it: <{url}>** (a free server: it sleeps when nobody visits it, "
        "and then the first page takes about a minute)"
    ]


def video(link: str) -> list[str]:
    return [f"**[Watch the demo video]({link})**"]


def headline(res: Json) -> list[str]:
    queries, runs = res["speed"]["queries"], res["load"]["runs"]
    best = max(queries.values(), key=lambda q: q["speedup"])
    served = max((r for k, r in runs.items() if k[:3] == "new"), key=lambda r: r["rps"])
    old, new = best["old_ms"]["median"], best["new_ms"]["median"]
    return [
        f"| {res['embed']['documents']:,} posts | {best['speedup']:.0f} times faster "
        f"| {served['p95_ms']:,.0f} ms |",
        "|---|---|---|",
        f"| in {res['embed']['chunks']:,} passages, every one of them compared with "
        "the question when you search by meaning "
        f"| than my first version: `{best['query']}` took {report.ms(old)} ms, now "
        f"{report.ms(new)} ms, with exactly the same ranking "
        f"| is what 95% of the answers stay under (p95) while {res['load']['clients']} "
        f"people search at once, on a laptop with {served['workers']} processes |",
    ]


# ---------------- the tables of labs 1 to 7, straight from the reports ----------------


class Tables:
    """Tables of docs/lab-reports.md, found by the start of their header line."""

    def __init__(self, text: str) -> None:
        self.lines = text.splitlines()

    def get(self, header: str) -> list[str]:
        at = next((i for i, ln in enumerate(self.lines) if ln.startswith(header)), None)
        if at is None:
            return []
        end = at
        while end < len(self.lines) and self.lines[end].startswith("|"):
            end += 1
        return self.lines[at:end]

    def cell(self, header: str, row: str, column: int) -> str:
        """One cell without its formatting; `row` is how the line starts."""
        line = next((ln for ln in self.get(header) if ln.startswith(row)), None)
        if line is None:
            return "?"
        cells = re.split(r"(?<!\\)\|", line)[1:-1]
        return cells[column].strip().strip("*`")

    def number(self, header: str, row: str, column: int) -> float:
        found = re.search(r"[\d,.]*\d", self.cell(header, row, column))
        return float(found[0].replace(",", "")) if found else float("nan")


EAGER = "| Version | Documents"
MEMORY, STORE = "| Representation | Peak build", "| Format | File size"
MERGE = "| Query | Matches | merge"
RARE, REPEAT, LENGTH = "| Term | df", "| tf | TF-IDF", "| Document | Length"
P5 = "| Query | Relevant = | P@5"
COVERED = "| Module | Statements"
BUILD, READING = "| Python | Executor", "| Threads | Wall"
CALLS, RACES = "| | GIL build", "| Shared update"
CRAWL, FETCH = "| Concurrency | Per-host", "| Approach | Wall"
BURST, LOAD = "| `/search` written as", "| Target | Route"


def lab(title: str, finding: str, *tables: tuple[str, list[str]]) -> list[str]:
    """One sentence for everybody, the tables for those who click."""
    lines = ["", f"**{title}** {finding}"]
    shown = [(name, rows) for name, rows in tables if rows]
    if shown:
        count = "the table" if len(shown) == 1 else f"{len(shown)} tables"
        lines += ["", f"<details><summary>{count}</summary>"]
        for name, rows in shown:
            lines += ["", f"{name}:", "", *rows]
        lines += ["", "</details>"]
    return lines


def measured(t: Tables, res: Json) -> list[str]:
    lab7 = json.loads((ROOT / "docs" / "lab07" / "results.json").read_text("utf-8"))
    machine = lab7["machine"]
    threads, processes = "| 3.15.3 (GIL) | threads | 12", "| 3.15.3 (GIL) | processes |"
    fastest = min(
        (ln for ln in t.get(BUILD) if ln.startswith(processes)),
        key=lambda ln: float(ln.split("|")[4]),
        default=processes,
    )
    prefix = "|".join(fastest.split("|")[:4])
    lines = [
        f"Everything was measured on one laptop ({machine['cpu']}, "
        f"{machine['physical_cores']} cores, Windows 11, Python 3.13 unless a table "
        "says otherwise) with the scripts in `scripts/`. The two tables above belong "
        "to lab 8; how each number came about is in "
        "[docs/lab-reports.md](docs/lab-reports.md).",
        *lab(
            "Lab 1, streams.",
            "Reading the corpus one post at a time needs "
            f"{t.cell(EAGER, '| lazy', 4)} of memory, loading it first "
            f"{t.cell(EAGER, '| eager', 4)}, for the same counts.",
            ("The first 2,000 posts, read in two ways", t.get(EAGER)),
        ),
        *lab(
            "Lab 2, the index.",
            "Numbers cost less than objects: an entry takes "
            f"{t.cell(MEMORY, '| `list[PlainPosting]`', 2)} as a plain Python object "
            f"and {t.cell(MEMORY, '| `array', 2)} in arrays. My own file format loads "
            f"in {t.cell(STORE, '| binary', 3)}, pickle in "
            f"{t.cell(STORE, '| pickle', 3)}."
            if t.get(MEMORY)
            else "An inverted index in three representations and two file formats.",
            ("Memory for the same index in four forms", t.get(MEMORY)),
            ("The same index in two file formats", t.get(STORE)),
            ("AND, OR, NOT: merging sorted lists or Python sets", t.get(MERGE)),
        ),
        *lab(
            "Lab 3, ranking.",
            "BM25 and TF-IDF both put the right newsgroup on top: precision@5 is "
            f"{t.cell(P5, '| **mean', 3)} and {t.cell(P5, '| **mean', 2)}. They "
            "differ in long posts and repeated words.",
            ("A rare word counts more than a common one", t.get(RARE)),
            ("Repeating a word helps less and less", t.get(REPEAT)),
            ("One mention in a short and in a very long post", t.get(LENGTH)),
            ("How many of the first five results are right", t.get(P5)),
        ),
        *lab(
            "Lab 4, tests and types.",
            "pyright finds no errors in strict mode. The tests run most of the code; "
            "the old measuring scripts are the part they leave out.",
            ("Test coverage at the end of lab 4", t.get(COVERED)),
        ),
        *lab(
            "Lab 5, many cores.",
            "Building the index with 12 threads is "
            f"{t.cell(BUILD, threads, 8)} as fast as with one, because of the GIL; "
            f"with {fastest.split('|')[3].strip()} processes it is "
            f"{t.cell(BUILD, prefix, 8)}. In the Python without a GIL 8 threads give "
            f"{t.cell(BUILD, '| 3.13.18t (no GIL) | threads | 8', 8)}.",
            ("Building the index", t.get(BUILD)),
            ("Only reading the files, with threads", t.get(READING)),
            ("Counting to a large number twice, in seconds", t.get(CALLS)),
            ("Updates lost when threads share a variable", t.get(RACES)),
        ),
        *lab(
            "Lab 6, the crawler.",
            f"One thread fetches 300 pages in {t.cell(CRAWL, '| 1 | 5', 3)} s one "
            f"after another and in {t.cell(CRAWL, '| 20 | 5', 3)} s with asyncio and "
            "20 requests on the way.",
            ("Crawling 300 pages of a local copy", t.get(CRAWL)),
            ("The same downloads with tasks and with threads", t.get(FETCH)),
        ),
        *lab(
            "Lab 7, the web service.",
            "One process answered "
            f"{t.number(LOAD, '| local, 1 worker, `def`', 3):.0f} searches per second, "
            f"four answered {t.number(LOAD, '| local, 4 workers', 3):.0f}.",
            ("20 searches at the same moment", t.get(BURST)),
            ("Load test", t.get(LOAD)),
        ),
        *lab(
            "Lab 8, the web service again.",
            load_finding(res),
            ("The same load test with the code of lab 7 and of lab 8", loads(res)),
            ("Opening the index", opening(res["speed"])),
            ("Computing the vectors, passages per second", threads_table(res["embed"])),
        ),
        "",
    ]
    return lines


def loads(res: Json) -> list[str]:
    return report.load_table(res)


def load_finding(res: Json) -> str:
    runs = res["load"]["runs"]
    old, new = runs["old-1"]["rps"], runs["new-1"]["rps"]
    return (
        f"With the faster search one process answers {new:,.0f} searches per second "
        f"instead of {old:,.0f}. The rest of the time goes into HTTP, the files of "
        "the posts and the snippets."
    )


def opening(speed: Json) -> list[str]:
    load = speed["load_ms"]
    return [
        "| Loader | Time (ms) |",
        "|---|---:|",
        f"| lab 2: three small arrays per word | {report.spread(load['old'])} |",
        f"| one block in memory | {report.spread(load['new'])} |",
        f"| one block mapped from the file | {report.spread(load['mmap'])} |",
    ]


def threads_table(embed: Json) -> list[str]:
    rates = embed["chunks_per_second"]
    return [
        "| Threads | Passages per second |",
        "|---:|---:|",
        *(f"| {n} | {rate:.0f} |" for n, rate in rates.items()),
    ]


# ---------------- all of it ----------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 08: README and lab report")
    parser.add_argument("--video", help="link to the demo video")
    args = parser.parse_args()

    res = report.need("results.json")
    if args.video:
        res["video"] = args.video
        path = report.DOCS / "results.json"
        path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    reports = REPORTS.read_text(encoding="utf-8")
    if "lab02" in res:
        note = "Measured during lab 08, with the code of the tag lab-07."
        reports = fill(reports, "BENCH", [note, *res["lab02"]["markdown"]])
    reports = fill(reports, "LAB8", report.section())
    REPORTS.write_text(reports, encoding="utf-8")

    text = README.read_text(encoding="utf-8")
    deployed = ROOT / "docs" / "lab07" / "deployed.json"
    url = res.get("deployed", json.loads(deployed.read_text("utf-8")))["url"]
    text = fill(text, "LIVE", live(url))
    if "video" in res:
        text = fill(text, "VIDEO", video(res["video"]))
    text = fill(text, "HEADLINE", headline(res))
    text = fill(text, "SPEED", speed(res["speed"]))
    text = fill(text, "QUALITY", quality(res["modes"]["rows"]))
    text = fill(text, "MEASURED", measured(Tables(reports), res))
    README.write_text(text, encoding="utf-8")
    print(f"README.md: {len(text.splitlines())} lines, numbers filled in")
    print(f"docs/lab-reports.md: {len(reports.splitlines())} lines")


def speed(data: Json) -> list[str]:
    return [
        "Lab 3 scored one post after another in a Python loop. Lab 8 does the same "
        "arithmetic on whole arrays in NumPy. Both give the same posts in the same "
        "order with the same scores; a test checks it.",
        "",
        *report.speed_table(data),
        "",
        *report.why_faster(data),
    ]


def quality(rows: list[Json]) -> list[str]:
    table = report.modes_table(rows)
    return [report.PRECISION, "", *table, "", *report.interpretation(rows)]


if __name__ == "__main__":
    main()
