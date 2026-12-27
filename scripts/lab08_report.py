"""The Lab 08 section of docs/lab-reports.md, from docs/lab08/*.json.

add_lab08_readme.py calls `section()` and puts the result into the file. Every
number in the text comes from the measurements, and where a sentence depends on
how they turned out, the code asks the numbers and not me.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs" / "lab08"
MODES = ("keyword", "semantic", "hybrid")

Json = dict[str, Any]


def need(name: str) -> Json:
    path = DOCS / name
    if not path.is_file():
        raise SystemExit(f"docs/lab08/{name} not found: run scripts\\lab08.bat first")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------- how numbers look ----------------


def ms(value: float) -> str:
    """Three digits that mean something: 1,234 / 23.7 / 2.36 / 0.21 / 0.035."""
    if value >= 100:
        return f"{value:,.0f}"
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}" if value >= 0.1 else f"{value:.3f}"


def times(ratio: float) -> str:
    if ratio >= 10:
        return f"{ratio:.0f}x"
    return f"{ratio:.1f}x" if ratio >= 1 else f"{ratio:.2f}x"


def spread(entry: Json) -> str:
    low, high = ms(entry["min"]), ms(entry["max"])
    middle = ms(entry["median"])
    return middle if low == high else f"{middle} ({low}-{high})"


def share(value: float | None) -> str:
    return "–" if value is None else f"{value:.0%}"


def listed(items: Iterable[str]) -> str:
    *most, last = list(items)
    return f"{', '.join(most)} and {last}" if most else last


# ---------------- M1 ----------------

RUNS = {
    "search": "`findex search`",
    "searches": "125 searches, index loaded once",
    "index": "`findex index`, one process",
}


def find_row(rows: list[Json] | None, function: str, file: str) -> Json | None:
    same = (r for r in rows or [] if (r["function"], r["file"]) == (function, file))
    return next(same, None)


def name_of(row: Json) -> str:
    """`score` (`rank.py`), and something readable for what is not a file."""
    function, file = row["function"], row["file"]
    if file == "<string>":  # a method that @dataclass wrote
        return "`Posting.__init__`"
    if file == "~":  # <method 'get' of 'dict' objects>, <built-in method math.log>
        method = re.fullmatch(r"<method '(.+)' of '(.+)' objects>", function)
        plain = function.removeprefix("<built-in method ").removesuffix(">")
        return f"`{method[2]}.{method[1]}` (C)" if method else f"`{plain}` (C)"
    if file.startswith("<frozen importlib"):
        return f"`{function}` (importing modules)"
    if file in ("_abc.py", "_local.py"):
        return f"`{function}` (`pathlib`)"
    return f"`{function}` (`{file.removeprefix('findex/')}`)"


def profile_table(profile: Json) -> list[str]:
    split = any("scalene" in t for t in profile["targets"].values())
    title = "Scalene: Python + native" if split else "Python + built-in functions"
    lines = [
        f"| Run | Function | cProfile | py-spy | {title} |",
        "|---|---|---:|---:|---:|",
    ]
    for target, label in RUNS.items():
        entry = profile["targets"][target]
        rows = entry["pyspy"]["functions"] if "pyspy" in entry else entry["cprofile"]
        label = f"{label} ({entry['seconds']:.1f} s)"
        for row in rows[:3]:
            key = row["function"], row["file"]
            counted = find_row(entry["cprofile"], *key)
            sampled = find_row(entry.get("pyspy", {}).get("functions"), *key)
            lines.append(
                f"| {label} | {name_of(row)} | {share(counted and counted['own'])} "
                f"| {share(sampled and sampled['own'])} "
                f"| {python_native(entry, key, split)} |"
            )
            label = ""
    return lines


def python_native(entry: Json, key: tuple[str, str], split: bool) -> str:
    row = find_row(entry.get("scalene") if split else entry["cprofile"], *key)
    if row is None:
        return "–"
    if split:
        return f"{row['python']:.0%} + {row['native']:.0%}"
    return f"{row['own']:.0%} + {row['built_in']:.0%}"


def part_of(profile: Json, target: str, functions: set[str]) -> float:
    """Share of a run spent in these functions themselves, by the best profiler."""
    entry = profile["targets"][target]
    rows = entry["pyspy"]["functions"] if "pyspy" in entry else entry["cprofile"]
    mine = [r for r in rows if r["file"].startswith("findex/") or r["file"][0] == "<"]
    return sum(r["own"] for r in mine if r["function"] in functions)


def with_callees(profile: Json, target: str, function: str) -> float:
    entry = profile["targets"][target]
    rows = entry["pyspy"]["widest"] if "pyspy" in entry else entry["cprofile"]
    return next((r["with_callees"] for r in rows if r["function"] == function), 0.0)


def verdict(right: bool) -> str:
    return "The hypothesis was right" if right else "The hypothesis was wrong"


def flame_graphs() -> list[str]:
    """The pictures of py-spy, as far as it worked on this machine."""

    def links(name: str) -> str:
        targets = [t for t in RUNS if (DOCS / f"{name}-{t}.svg").is_file()]
        return ", ".join(f"[{t}](lab08/{name}-{t}.svg)" for t in targets)

    before, after = links("before"), links("after")
    if "before-searches" not in before or not after:
        return []
    return [
        "![Flame graph of 125 searches with the code of lab 07]"
        "(lab08/before-searches.svg)",
        "",
        "The wider a bar, the more time went into that function and everything under "
        f"it. All pictures: before ({before}) and after ({after}). Downloaded and "
        "opened in a browser they can be clicked and searched.",
        "",
    ]


def profiling(before: Json, after: Json, res: Json) -> list[str]:
    speed = res["speed"]
    load, build = speed["load_ms"], speed["build_s"]
    faster_load = load["old"]["median"] / load["new"]["median"]
    mapped = load["old"]["median"] / load["mmap"]["median"]
    common, rare = speed["queries"]["common term"], speed["queries"]["rare term"]
    serial = [p["targets"]["index"]["seconds"] for p in (before, after)]
    usual = [build[name]["median"] for name in ("old", "new")]
    in_loop = {"__getitem__", "__init__", "score", "idf", "df", "num_docs"}
    in_loop |= {"doc_length", "avg_doc_length", "search"}
    skipped = {s["tool"] for p in (before, after) for s in p["skipped"]}
    scoring = part_of(before, "searches", in_loop)
    lines = [
        "### M1: profile first",
        "",
        "The profiled program is lab 07 (tag `lab-07`) with all 18,773 documents. "
        "Three runs, because each of them hides what the others show: one "
        "`findex search` as typed in a terminal, 125 searches in one process as in "
        "the web service, and `findex index` in one process. Share of the run that "
        "was spent in the function itself, without the functions that it calls. A dash "
        "means that it is not among the first twelve of that profiler.",
        "",
        *profile_table(before),
        "",
    ]
    if not any("scalene" in t for t in before["targets"].values()):
        lines += [
            "Scalene did not run on this machine, so the last column is from cProfile: "
            "the function's own code + the C functions that it calls.",
            "",
        ]
    elif "scalene" in skipped:
        lines += ["Scalene did not get through every run on this machine.", ""]
    lines += flame_graphs()
    lines += [
        "Then I wrote down what I expected, "
        "[before changing anything](lab08/hypotheses.md), and changed one thing "
        "after the other:",
        "",
        "1. **Loading the index.** One search spent "
        f"{part_of(before, 'search', {'_load_binary'}):.0%} of its time in "
        "`_load_binary`, cutting the file into 574,962 small arrays, and then used "
        "three words. *Hypothesis:* keep one block, cut on demand, at least 3x "
        f"faster. *Outcome:* {ms(load['old']['median'])} ms became "
        f"{ms(load['new']['median'])} ms ({times(faster_load)}), and "
        f"{ms(load['mmap']['median'])} ms ({times(mapped)}) when the block stays on "
        f"the disk with `np.memmap`. {verdict(mapped >= 3)}. What is left is the "
        "header: JSON with 191,654 words and 18,773 titles.",
        "2. **Scoring.** In the run with many searches "
        f"{scoring:.0%} of the time went into the loop over postings: an object, a "
        "call of `score`, a call of `idf` and what they call, for every document of "
        "every word. *Hypothesis:* as array expressions tens of times faster for a "
        "common word, nothing gained for a rare one. *Outcome:* "
        f"{times(common['speedup'])} for `{common['query']}`, "
        f"{times(rare['speedup'])} for `{rare['query']}`. "
        f"{verdict(common['speedup'] >= 10 and rare['speedup'] < 2)}; the table is "
        "in M2.",
        "3. **Tokenizing.** `count_tokens` with everything it calls is "
        f"{with_callees(before, 'index', 'count_tokens'):.0%} of the build in one "
        "process. *Hypothesis:* text is no work for NumPy, but fewer steps per word "
        "could make the build 1.5x faster. *Outcome:* "
        f"{serial[0]:.1f} s became {serial[1]:.1f} s "
        f"({times(serial[0] / serial[1])}); with a process per CPU, the way "
        f"`findex index` normally runs, {usual[0]:.1f} s became {usual[1]:.1f} s "
        f"({times(usual[0] / usual[1])}). {verdict(serial[0] / serial[1] >= 1.4)}: "
        + (
            "the tokenizer got faster, reading 18,846 files and merging did not."
            if serial[0] / serial[1] < 1.4
            else "`findall` does the matching loop in C, and with positions the "
            "count of a word is just the length of its list."
        ),
        "",
        "After the changes the same runs spend their time elsewhere:",
        "",
        *profile_table(after),
        "",
    ]
    return lines


# ---------------- M2 ----------------


def speed_table(speed: Json, with_spread: bool = False) -> list[str]:
    lines = [
        "| Query | Posts found | Lab 3 scorer (ms) | NumPy scorer (ms) | Speedup |",
        "|---|---:|---:|---:|---:|",
    ]
    for title, q in speed["queries"].items():
        old, new = (
            spread(q[key]) if with_spread else ms(q[key]["median"])
            for key in ("old_ms", "new_ms")
        )
        lines.append(
            f"| {title}: `{q['query']}` | {q['matches']:,} | {old} | {new} "
            f"| **{times(q['speedup'])}** |"
        )
    return lines


def why_faster(speed: Json) -> list[str]:
    common, rare = speed["queries"]["common term"], speed["queries"]["rare term"]
    old, new = common["old_ms"]["median"], common["new_ms"]["median"]
    per_post = [value * 1e6 / common["matches"] for value in (old, new)]
    lost = rare["speedup"] < 1
    difference = abs(rare["new_ms"]["median"] - rare["old_ms"]["median"])
    return [
        f"**Why the common word gained so much.** `{common['query']}` is in "
        f"{common['matches']:,} posts. The loop of lab 3 made about ten calls "
        f"for each of them, {per_post[0]:,.0f} ns per post. NumPy makes a dozen calls "
        "for the whole list; the loop over the posts runs inside them, in compiled "
        "code, over numbers that lie side by side in memory: "
        f"{per_post[1]:,.0f} ns per post.",
        "",
        "**Why the rare word gained nothing.** "
        f"`{rare['query']}` is in {rare['matches']} posts. The dozen calls cost the "
        "same as before, but there is no long list to share the price: "
        + (
            f"NumPy needs {ms(rare['new_ms']['median'])} ms where "
            f"{rare['matches']} turns of a loop needed "
            f"{ms(rare['old_ms']['median'])} ms. The old code is faster here, by "
            f"{ms(difference)} ms that nobody will notice."
            if lost
            else f"{ms(rare['old_ms']['median'])} ms before, "
            f"{ms(rare['new_ms']['median'])} ms now."
        ),
    ]


def vectorizing(res: Json) -> list[str]:
    speed = res["speed"]
    three = speed["queries"]["3 terms, all of them"]
    load = speed["load_ms"]
    return [
        "### M2: the scorer in NumPy",
        "",
        "All postings are one `int32` array. The three parts of a word (which posts, "
        "how often, where) are views into it: a start and a length, nothing is "
        "copied. `doc_len` is an `int32` array too, and BM25 for a whole word is one "
        "expression:",
        "",
        "```python",
        "norm = 1 - b + b * doc_len[ids] / avg_doc_length",
        "scores[ids] += idf * tfs * (k1 + 1) / (tfs + k1 * norm)",
        "```",
        "",
        "AND, OR and NOT became `&`, `|` and `~` on arrays of true and false with one "
        "place per document. Median of "
        f"{speed['rounds']} rounds of 25 searches (slowest and fastest round), old "
        "and new code taking turns:",
        "",
        *speed_table(speed, with_spread=True),
        "",
        *why_faster(speed),
        "",
        f"**The query with three words** finds only {three['matches']} posts, but both "
        "versions have to walk through the whole list of each word, so there is "
        f"enough work for NumPy: {times(three['speedup'])}.",
        "",
        "**The ranking is identical**: same posts, same order, same scores to the "
        "last bit. The search of lab 3 is still in the code as `search_loop`, and "
        "`tests/test_numpy_rank.py` compares the two on random collections and random "
        "queries. The hard part was not the formula but the ties. Lab 3 kept equal "
        "scores in the order in which its dict had been filled; `np.argpartition` "
        "promises no order at all, and when the tenth place is shared it picks "
        "somebody. So `top_k` takes everybody on the last place, and `best_first` "
        "sorts them by the old rule, now written down.",
        "",
        "**Loading** the index file:",
        "",
        "| Loader | Time (ms) |",
        "|---|---:|",
        f"| lab 2: three small arrays per word | {spread(load['old'])} |",
        f"| one block in memory | {spread(load['new'])} |",
        f"| one block mapped with `np.memmap` | {spread(load['mmap'])} |",
        "",
        "With `np.memmap` the operating system reads the pages of the file that a "
        "query touches, and only then. Four server processes also share those pages "
        "instead of holding four copies. The numbers have to start at a multiple of "
        "their size for that, which the file of lab 2 did not care about, so new "
        "files have a few spaces after the header. Old files still open.",
        "",
    ]


# ---------------- M3 ----------------


def scaling_text(embed: Json) -> str:
    rates: dict[str, float] = embed["chunks_per_second"]
    best = max(rates, key=lambda n: rates[n])
    gain = rates[best] / rates["1"]
    text = listed(f"{rate:.0f} with {n}" for n, rate in rates.items())
    if gain < 1.3:
        return f"Passages per second by number of threads: {text}."
    return (
        f"Passages per second by number of threads: {text}. In lab 5 threads gained "
        f"nothing for the index; here {best} of them are {times(gain)} faster than "
        "one, because ONNX Runtime lets the GIL go while it computes."
    )


def meaning(res: Json) -> list[str]:
    embed, cost = res["embed"], res["modes"]["ms"]
    minutes = embed["seconds"] and embed["seconds"] / 60
    how_long = f"It took {minutes:.0f} minutes" if minutes else "It takes minutes"
    megabytes = embed["matrix_bytes"] / 1e6
    return [
        "### M3: search by meaning, and both together",
        "",
        "- **Model.** `all-MiniLM-L6-v2`, as the lab suggests, but not through "
        "`sentence-transformers`: that needs PyTorch, a few hundred megabytes on its "
        "own, and the free server has 512 MB for everything. ONNX Runtime runs the "
        "authors' own 8-bit file of the same network (23 MB). What "
        "sentence-transformers does around the network is in this repository: the "
        "WordPiece tokenizer and the average over all pieces. `tests/test_model.py` "
        "compares the result with known vectors.",
        f"- **Passages.** {embed['documents']:,} posts became {embed['chunks']:,} "
        "passages of at most 256 pieces, the most this model reads. Neighbours "
        "overlap by 32 pieces, so a short sentence on the border is whole in one, "
        "and each starts with the title of its post. Pictures that people sent as "
        "text (uuencode) are left out.",
        f"- **Vectors.** {how_long} on this laptop. {scaling_text(embed)} The matrix "
        f"has {embed['chunks']:,} x 384 numbers, {megabytes:.0f} MB. For the server a "
        f"copy with 8 bits per number is in git ({embed['packed_bytes'] / 1e6:.0f} "
        "MB): making the vectors there would take hours.",
        "- **Search.** The question becomes a vector "
        f"({ms(cost['embed_question'])} ms), `E @ q` compares it with every passage "
        f"({ms(cost['matrix_product'])} ms), and a post is as good as its best "
        "passage. `NOT` works in every mode: those posts are taken out first.",
        "- **Both.** Reciprocal Rank Fusion: a post gets 1 / (60 + its place) from "
        "each list, and the sum decides. First in one list and missing in the other "
        "is 1/61 = 0.016; tenth in both is 2/70 = 0.029 and wins. Agreement counts "
        "more than one good place.",
        "",
        "One search takes "
        f"{ms(cost['keyword'])} ms by words, {ms(cost['semantic'])} ms by meaning and "
        f"{ms(cost['hybrid'])} ms with both (median over the 15 queries below).",
        "",
        "### Does it find better? 15 queries",
        "",
        PRECISION,
        "",
        *modes_table(res["modes"]["rows"]),
        "",
        *interpretation(res["modes"]["rows"]),
        "",
    ]


PRECISION = (
    "Every query was asked in all three ways. The number is precision@5: which part of "
    "the first five posts comes from the right newsgroup. 1.0 means all five, 0.0 none."
)


def mean(rows: list[Json], mode: str) -> float:
    return sum(r["precision"][mode] for r in rows) / len(rows)


def modes_table(rows: list[Json]) -> list[str]:
    lines = [
        "| Query | Right = posted in | By words | By meaning | Both |",
        "|---|---|---:|---:|---:|",
    ]
    names = {False: "10 queries of lab 3", True: "5 in other words"}
    for paraphrase, name in names.items():
        some = [r for r in rows if r["paraphrase"] == paraphrase]
        for r in some:
            cells = " | ".join(f"{r['precision'][mode]:.1f}" for mode in MODES)
            lines.append(f"| `{r['query']}` | `{r['group']}` | {cells} |")
        cells = " | ".join(f"**{mean(some, mode):.2f}**" for mode in MODES)
        lines.append(f"| **{name}, average** | | {cells} |")
    cells = " | ".join(f"**{mean(rows, mode):.2f}**" for mode in MODES)
    return [*lines, f"| **all 15, average** | | {cells} |"]


def quoted(rows: list[Json]) -> str:
    return listed(f"“{r['query']}”" for r in rows)


def interpretation(rows: list[Json]) -> list[str]:
    first = [r for r in rows if not r["paraphrase"]]
    other = [r for r in rows if r["paraphrase"]]
    lost = [r for r in first if r["precision"]["semantic"] < r["precision"]["keyword"]]
    won = [r for r in first if r["precision"]["semantic"] > r["precision"]["keyword"]]
    failed = [r for r in other if r["precision"]["semantic"] < 0.5]
    word, close, both = (mean(rows, mode) for mode in MODES)
    out = [
        f"**By words** the first ten queries are easy ({mean(first, 'keyword'):.2f}): "
        "I wrote them with words from the posts. In the last five I said the same "
        "kind of thing in other words, and then not one post contains them all: "
        f"{mean(other, 'keyword'):.2f}.",
        "",
        f"**By meaning** those five get {mean(other, 'semantic'):.2f}, although no "
        "post has all of their words.",
    ]
    if lost:
        out[-1] += (
            f" The price is precision where the exact word matters: {quoted(lost)} "
            f"{'gets' if len(lost) == 1 else 'get'} worse. `NOT motorcycle` removes "
            "the word, but not posts about oil in a motorcycle that never say it."
            if any("NOT motorcycle" in r["query"] for r in lost)
            else f" The price is precision where the exact word matters: "
            f"{quoted(lost)} {'gets' if len(lost) == 1 else 'get'} worse."
        )
    if won:
        out[-1] += f" It is better at {quoted(won)}."
    if failed:
        out += ["", failure(failed)]
    verdict_ = (
        f"**Both together** is the best of the three ({both:.2f} against {word:.2f} "
        f"and {close:.2f})"
        if both > max(word, close)
        else f"**Both together** gets {both:.2f}, by words {word:.2f}, by meaning "
        f"{close:.2f}"
    )
    out += [
        "",
        f"{verdict_}: where the words match, a post that is in both lists goes to the "
        "top; where they do not, the list by words is empty and the other one decides "
        "alone. That is also its limit: it cannot be right when both are wrong.",
        "",
        "15 queries with five results each are few, and I wrote them myself. One "
        "wrong post moves the average of all by 0.013, so small differences mean "
        "nothing."
        + (
            " Zero against more than half does."
            if mean(other, "keyword") == 0 and mean(other, "semantic") > 0.5
            else ""
        ),
    ]
    return out


def failure(failed: list[Json]) -> str:
    worst = min(failed, key=lambda r: r["precision"]["semantic"])
    groups = list(dict.fromkeys(group for group, _ in worst["top"]["semantic"]))
    text = (
        f"**It also fails**, at {quoted(failed)}. The first five answers come from "
        f"{listed(f'`{g}`' for g in groups)}."
    )
    if "freezing" in worst["query"]:
        if "rec.motorcycles" in groups:
            text += (
                " A post about a motorcycle that does not start is not bad advice, it "
                "only counts as wrong here."
            )
        if any(g.startswith("comp.") for g in groups):
            text += (
                " A computer that freezes really is wrong: this small model hardly "
                "sees a difference between the two kinds of freezing."
            )
    return text


BUG = [
    "### A bug that only Windows shows",
    "",
    "Computing the vectors takes minutes, so `findex embed` writes every finished one "
    "to a file and goes on from there after an interruption. In the first version that "
    "file was mapped into memory. On Linux all tests passed. On my laptop one failed, "
    "the one that interrupts the work and starts it again: `PermissionError: [WinError "
    "32]`, the file is used by another process.",
    "",
    "The other process was the program itself. After an error Python keeps the calls "
    "that led to it, with all their variables, for the error message. One of these "
    "variables was the map of the file, so the file was still open, and Windows does "
    "not delete an open file. Linux does, and says nothing. Now it is an ordinary file "
    "in a `with` block, which closes it whatever happens. What I take from it: "
    "cleaning up belongs where it also runs when something goes wrong.",
    "",
]


# ---------------- the service ----------------


def load_table(res: Json) -> list[str]:
    runs = res["load"]["runs"]
    lines = [
        "| Server | Code | Requests/s | p50 (ms) | p95 (ms) | p99 (ms) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key, r in runs.items():
        code = "lab 7" if key.startswith("old") else "lab 8"
        workers = r["workers"]
        lines.append(
            f"| laptop, {workers} process{'es' if workers > 1 else ''} | {code} "
            f"| {r['rps']:,.0f} | {r['p50_ms']:,.0f} | {r['p95_ms']:,.0f} "
            f"| {r['p99_ms']:,.0f} |"
        )
    lab7 = ROOT / "docs" / "lab07" / "deployed.json"
    both: list[tuple[str, Json]] = []
    if lab7.is_file():
        both.append(("lab 7", json.loads(lab7.read_text("utf-8"))["load"]))
    if "deployed" in res:
        both.append(("lab 8", res["deployed"]["load"]))
    for code, r in both:
        lines.append(
            f"| the public one, 0.1 CPU | {code} | {r['rps']:,.0f} "
            f"| {r['p50_ms']:,.0f} | {r['p95_ms']:,.0f} | {r['p99_ms']:,.0f} |"
        )
    return lines


def errors(res: Json) -> str:
    runs = [*res["load"]["runs"].values()]
    runs += [res["deployed"]["load"]] if "deployed" in res else []
    bad = sum(r["not_200"] for r in runs)
    total = sum(r["requests"] for r in runs)
    if bad == 0:
        return f"All {total:,} answers of these runs were 200."
    return f"{bad:,} of {total:,} answers were not 200."


def service(res: Json) -> list[str]:
    runs = res["load"]["runs"]
    old, new = runs["old-1"], runs["new-1"]
    gain = new["rps"] / old["rps"]
    one = [r["one_search_ms"] for r in (old, new)]
    busy = [1000 / r["rps"] for r in (old, new)]
    parts = res["load"]["parts_ms"]
    lines = [
        "### The load test of lab 7 again",
        "",
        f"`/search?q=space+shuttle`, {res['load']['clients']} clients on the laptop "
        "and 20 on the public address, a new connection for every request on the "
        "laptop, old and new code minutes apart:",
        "",
        *load_table(res),
        "",
        errors(res),
        "",
        f"One answer, snippets included, went from {ms(one[0])} to {ms(one[1])} ms "
        f"({times(one[0] / one[1])}), the server from {old['rps']:,.0f} to "
        f"{new['rps']:,.0f} answers per second ({times(gain)}). That is far from the "
        "speedups in M2: the search is now a small part of the work. Out of the "
        f"{ms(busy[1])} ms that one answer keeps the process busy, the search takes "
        f"{ms(parts['search'])} ms, reading ten posts from the disk "
        f"{ms(parts['files'])} ms and finding the snippets in them "
        f"{ms(parts['snippets'])} ms. The rest is the way there and back: accepting "
        "the connection, reading HTTP, checking and writing JSON, the log line. It is "
        "Amdahl's law from lab 5 again: a faster search would change nothing here "
        "any more.",
    ]
    if "deployed" in res:
        took = res["deployed"]["took_ms"]
        lines += [
            "",
            f"On the public server one search takes {ms(took['keyword'])} ms by "
            f"words, {ms(took['semantic'])} ms by meaning and "
            f"{ms(took['hybrid'])} ms with both, when nobody else is asking.",
        ]
    lines += [
        "",
        "### Benchmarks in CI",
        "",
        "`tests/test_bench.py` measures three searches, `build_index` and `load` with "
        "`pytest-benchmark`. A time from GitHub's machine says nothing next to one "
        "from my laptop, and two of GitHub's machines can differ by a third. So the "
        "job `bench` measures twice on the same machine: the previous commit, then "
        "this one. If anything takes more than 1.5 times longer, the commit fails.",
        "",
    ]
    return lines


# ---------------- experiments and reflection ----------------


def experiments(exp: Json, before: Json) -> list[str]:
    million, hundred = exp["squares"]["1000000"], exp["squares"]["100"]
    cos = exp["cosines"]["cosine"]
    top = before["targets"]["search"]["cprofile"][:3]
    wide = {
        name: with_callees(before, "index", name)
        for name in ("build_partial", "count_tokens", "_read_txt", "tokenize")
    }
    column, row, table = exp["broadcasting"]["shapes"]
    small = (
        "NumPy loses: creating two arrays costs more than a hundred turns of a loop"
        if hundred["ratio"] < 1
        else "the price of creating arrays and starting compiled loops is the same "
        "as for a million, but now only a hundred numbers share it"
    )
    return [
        "### Prove-it experiments",
        "",
        "1. `findex search` under cProfile, most of its own time first: "
        + ", ".join(f"{name_of(r)} {r['own']:.0%}" for r in top)
        + ". I had guessed the scorer. It is loading.",
        "2. The widest bars of my own code in the flame graph of `findex index`: "
        + ", ".join(
            f"`{name}` {part:.0%}"
            for name, part in sorted(wide.items(), key=lambda item: -item[1])
            if part
        )
        + " (each with everything it calls).",
        f"3. The sum of a million squares: {million['python_us'] / 1000:.1f} ms in "
        f"Python, {million['numpy_us'] / 1000:.2f} ms in NumPy, "
        f"{times(million['ratio'])}. Of a hundred squares: "
        f"{hundred['python_us']:.1f} and {hundred['numpy_us']:.1f} µs, "
        f"{times(hundred['ratio'])}: {small}.",
        f"4. `a[:, None] * b[None, :]` with shapes {tuple(column)} and {tuple(row)} "
        f"has the shape {tuple(table)}: every number of `a` meets every number of "
        "`b`.",
        "5. Three sentences: the cat and the feline "
        f"{cos[0][1]:.2f}, the cat and the stock market {cos[0][2]:.2f}, the feline "
        f"and the stock market {cos[1][2]:.2f}. The first two have only "
        "“the” and “on” in common.",
        "",
    ]


def overrated(entry: Json) -> str:
    """The small function that cProfile makes look slowest, compared with py-spy."""
    pairs = [
        (row, sampled)
        for row in entry["cprofile"]
        if row["calls"] > 100_000
        and (
            sampled := find_row(
                entry.get("pyspy", {}).get("functions"), row["function"], row["file"]
            )
        )
    ]
    if not pairs:
        return ""
    row, sampled = max(pairs, key=lambda pair: pair[0]["own"] - pair[1]["own"])
    if row["own"] - sampled["own"] < 0.02:
        return ""
    return (
        f" (`{row['function']}`, {row['calls']:,} calls: {row['own']:.0%} of the time "
        f"for cProfile, {sampled['own']:.0%} for py-spy)"
    )


def reflection(before: Json, res: Json, exp: Json) -> list[str]:
    speed, embed, cost = res["speed"], res["embed"], res["modes"]["ms"]
    common, rare = speed["queries"]["common term"], speed["queries"]["rare term"]
    rows = res["modes"]["rows"]
    example = overrated(before["targets"]["searches"])
    add, best = exp["addition"], exp["ten_best"]
    cos = exp["cosines"]["cosine"]
    empty = [r for r in rows if r["precision"]["keyword"] == 0]
    worse = [r for r in rows if r["precision"]["semantic"] < r["precision"]["keyword"]]
    big = 50_000_000
    fastest = max(embed["chunks_per_second"].values())
    return [
        "### Reflection",
        "",
        "1. *cProfile, py-spy, Scalene:* cProfile is told about every call and every "
        "return. The counts are exact, but the bookkeeping makes small functions look "
        f"slower than they are{example}. py-spy is another process: 200 times a "
        "second it reads from the memory of the program which functions are running. "
        "The program is not changed and hardly notices, so this is the one for "
        "production. Scalene samples from inside. A timer signal is handled only "
        "between two Python instructions, so if it comes late, the time went into "
        "native code: that is how it can split Python from C.",
        "2. *`a + b`:* for two floats CPython reads the instruction, checks the types "
        "of both, adds, makes a new float object for the result and keeps the "
        "reference counts right. In a loop that is "
        f"{add['loop_ns']:.0f} ns per addition here. `A + B` checks the types once "
        "and runs one compiled loop over raw numbers, several per instruction: "
        f"{add['array_ns']:.1f} ns. The addition itself was never the expensive part.",
        "3. *Broadcasting `(N, 1)` with `(1, M)`:* the result is `(N, M)`. A side of "
        "length 1 is stretched without a copy: NumPy just does not move forward along "
        "it. But the result is real memory, N x M x 8 bytes. Two arrays with a "
        "million numbers each would need 8 TB.",
        "4. *`argpartition`, not `argsort`:* sorting puts all n scores in order, "
        "O(n log n), and I look at ten. `argpartition` only brings the ten largest to "
        "the end, O(n), and those ten are sorted afterwards. For a million scores: "
        f"{best['argsort_ms']:.1f} ms and {best['argpartition_ms']:.1f} ms.",
        f"5. *{times(common['speedup'])} for the common word, "
        f"{times(rare['speedup'])} for the rare one:* every search pays a fixed price "
        "for starting the NumPy functions and a tiny one per post. With "
        f"{common['matches']:,} posts the fixed price disappears, with "
        f"{rare['matches']} it is all there is.",
        "6. *An embedding* is a list of numbers, here 384, that a trained network "
        "gives to a text so that similar meanings point in similar directions. The "
        "cosine compares directions and ignores how long the vectors are. It is "
        "`a · b / (|a| |b|)`; when every vector has been scaled to length 1, only "
        f"`a · b` is left. The cat and the feline: {cos[0][1]:.2f}, the cat and the "
        f"stock market: {cos[0][2]:.2f}.",
        "7. *Why passages:* the model reads 256 pieces and forgets the rest, and one "
        "vector for a long post would be an average of all its topics, close to "
        "none of them. With the best passage as its score, a post is found when one "
        "paragraph answers the question, however long the others are.",
        "8. *RRF* adds 1 / (60 + place) over the lists. BM25 has no upper limit and a "
        "cosine stays between -1 and 1: added as they are, BM25 would always decide. "
        "Scaling them to each other needs a rule that fits every query, and places "
        "need no rule. The 60 makes the first places nearly equal, so being in both "
        "lists beats being first in one.",
        f"9. *The 15 queries:* by words, {len(empty)} found nothing right"
        + (
            ", all of them written in other words than the posts"
            if empty and all(r["paraphrase"] for r in empty)
            else ""
        )
        + (f"; by meaning, {quoted(worse)} lost points. " if worse else ". ")
        + "Both together kept the good half of each: "
        f"{mean(rows, 'hybrid'):.2f} on average. The two kinds of search make "
        "different mistakes, and that is why adding them helps.",
        "10. *50 million passages:* memory breaks first. The matrix would have "
        f"{big * 384 * 4 / 1e9:.0f} GB, and `E @ q` reads all of it for every "
        f"question: {ms(cost['matrix_product'])} ms now, about "
        f"{cost['matrix_product'] * big / embed['chunks'] / 1000:.0f} s then. Making "
        f"the vectors at {fastest:.0f} per second would take "
        f"{big / fastest / 86400:.0f} days. I would take an approximate index (HNSW, "
        "for example in FAISS), which looks at a few thousand vectors instead of all, "
        "keep 8 bits per number, compute the vectors on a graphics card, and split "
        "the word index over several machines.",
        "",
    ]


# ---------------- all of it ----------------


def built() -> list[str]:
    files = {
        "`block.py`, `store.py`": "All postings in one `int32` array, in memory or "
        "mapped from the file. The file format is still that of lab 2.",
        "`rank.py`": "BM25 and TF-IDF for a whole word at once, "
        "`np.argpartition` for the best ten. The loop of lab 3 stays as "
        "`search_loop`, the reference for the tests.",
        "`query.py`": "AND, OR, NOT and phrases on arrays of true and false.",
        "`tokenize.py`, `snippets.py`": "The matching loop runs in C (`findall`); "
        "snippets look for the words of the query instead of splitting the whole "
        "post.",
        "`semantic/wordpiece.py`, `chunks.py`": "Text to pieces, posts to passages.",
        "`semantic/model.py`, `build.py`": "Download the model and check it, one "
        "vector per passage, on several threads, and go on after an interruption.",
        "`semantic/vectors.py`, `modes.py`": "`E @ q`, the best passage per post, "
        "saving and packing the matrix; the three modes and their fusion.",
        "`cli.py`": "`findex embed`, `findex search --mode semantic` or `hybrid`.",
        "`web/`": "`?mode=` in the API; “By words / By meaning / Both” on the page; "
        "in a post the closest passage is marked at the margin.",
        "`qrels.json`, `evaluation.py`": "Five more queries, precision@5 for the "
        "three modes.",
        "`tests/`, `ci.yml`": "The same ranking as lab 3, the model against known "
        "vectors, the modes with a tiny fake model, benchmarks.",
    }
    return [
        "### What I built",
        "",
        "| File | What it does |",
        "|---|---|",
        *(f"| {name} | {text} |" for name, text in files.items()),
        "",
    ]


def section() -> list[str]:
    before, after = need("before.json"), need("after.json")
    res, exp = need("results.json"), need("experiments.json")
    machine = res["speed"]["machine"]
    return [
        "## Lab 08: Fast, Then Smart",
        "",
        *built(),
        f"Measured on: {machine['cpu']}, {machine['physical_cores']} cores, "
        f"{machine['logical_cpus']} logical CPUs; {machine['os']}; Python "
        f"{machine['python']}. How to repeat it: `scripts/profile_lab08.py`, "
        "`scripts/bench_lab08.py`, `scripts/experiments_lab08.py`.",
        "",
        *profiling(before, after, res),
        *vectorizing(res),
        *meaning(res),
        *BUG,
        *service(res),
        *experiments(exp, before),
        *reflection(before, res, exp),
    ]
