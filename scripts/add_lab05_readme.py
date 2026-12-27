"""Write the Lab 05 section of docs/lab-reports.md from docs/lab05/*.json.

    uv run python scripts/add_lab05_readme.py

Every number in the section comes from the measurements, and the sentences
that interpret them are chosen by the numbers too (for example "did not speed
up" vs "sped up a little"). Running it again replaces the old section.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "docs" / "lab-reports.md"
DOCS = ROOT / "docs" / "lab05"
START, END = "<!-- LAB5:START -->", "<!-- LAB5:END -->"
EXECUTOR_ORDER = {"serial": 0, "threads": 1, "processes": 2}


def load(name: str) -> dict[str, Any] | None:
    path = DOCS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def med(values: list[float]) -> float:
    return statistics.median(values)


class Config:
    def __init__(self, raw: dict[str, Any]) -> None:
        runs: list[dict[str, Any]] = raw["runs"]
        self.build: str = raw["build"]
        self.executor: str = raw["executor"]
        self.workers: int = raw["workers"]
        self.walls = [r["wall_s"] for r in runs]
        self.wall = med(self.walls)
        self.cpu = med([r["cpu_s"] for r in runs])
        self.rss = med([r["peak_rss"] for r in runs]) / 2**20
        self.merge = med([r["merge_s"] for r in runs])
        self.python: str = runs[0]["python"]
        self.gil: bool = runs[0]["gil_enabled"]
        self.sha: str | None = runs[0].get("sha256")
        self.docs: int = runs[0]["docs"]
        self.speedup = 1.0

    @property
    def label(self) -> str:
        return f"{self.python} ({'GIL' if self.gil else 'no GIL'})"


def fmt_s(x: float) -> str:
    return f"{x:.2f}"


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def n_of(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def build_section() -> str:
    results = load("results.json")
    if results is None:
        raise SystemExit("docs/lab05/results.json not found: run bench_lab05.py first")
    gil_exp = load("experiments-gil.json")
    ft_exp = load("experiments-ft.json")
    machine: dict[str, Any] = results.get("machine", {})

    configs = [Config(c) for c in results["configs"].values() if c["runs"]]
    configs.sort(
        key=lambda c: (c.build != "gil", EXECUTOR_ORDER[c.executor], c.workers)
    )
    serial = {c.build: c for c in configs if c.executor == "serial"}
    for c in configs:
        base = serial.get(c.build)
        c.speedup = base.wall / c.wall if base else float("nan")

    def of(build: str, executor: str) -> list[Config]:
        return [c for c in configs if c.build == build and c.executor == executor]

    s_gil = serial["gil"]
    threads = of("gil", "threads")
    procs = of("gil", "processes")
    ft_threads = of("ft", "threads")
    ft_serial = serial.get("ft")
    best_t = max(threads, key=lambda c: c.speedup)
    many_t = max(threads, key=lambda c: c.workers)
    best_p = max(procs, key=lambda c: c.speedup)
    best_ft = max(ft_threads, key=lambda c: c.speedup) if ft_threads else None
    shas = {c.sha for c in configs if c.sha}
    runs_n = results.get("runs_per_config", 3)

    out: list[str] = [START, "## Lab 05: Concurrency and the GIL", ""]

    # ---------------- what / how ----------------
    out += [
        "### What I built",
        "",
        "- `build_index` is split into **`build_partial(doc_paths)`** (map) and "
        "**`merge(partials)`** (reduce), in `src/findex/parallel.py`. Workers "
        "get file *paths*, not documents, and send back compact `array('I')` "
        "postings. Each chunk gets its doc_id range up front; files skipped for "
        "bad UTF-8 leave holes that `merge` closes.",
        "- **`findex index --workers N --executor {serial,threads,processes}`**: "
        "the same `build_partial` + `merge` under a plain loop, a "
        "`ThreadPoolExecutor` or a `ProcessPoolExecutor` (start method "
        '`spawn`, launch code behind `if __name__ == "__main__":`).',
        "- A failing worker fails the whole build with `IndexBuildError`; its "
        "original traceback is printed (it travels back from the worker "
        "process), chunks not started yet are cancelled, nothing hangs.",
        "- Tests (`tests/test_parallel.py`): serial, threads and processes "
        "write **byte-identical** index files, identical to the lab 04 "
        "`build_index`, also with a badly encoded file and a `.jsonl` file "
        "in the corpus; worker crashes; progress; the CLI.",
        "- `--executor processes` is the default"
        + (
            f": it won on this machine ({best_p.speedup:.1f}x with "
            f"{best_p.workers} workers)."
            if best_p.speedup > 1.1
            else "."
        ),
        "",
        "```sh",
        "uv run findex index data/20news --out index.bin                  "
        "# processes, one per CPU",
        "uv run findex index data/20news --out index.bin --executor threads -w 4",
        "uv run python scripts/bench_lab05.py run --corpus data/20news --runs 3",
        "uv run --no-project --python 3.13 --with matplotlib python "
        "scripts/plot_lab05.py",
        "uv run python scripts/add_lab05_readme.py   # writes this section",
        "```",
        "",
    ]

    # ---------------- machine + method ----------------
    phys = machine.get("physical_cores")
    out += [
        "### Machine and method",
        "",
        f"- CPU: **{machine.get('cpu', 'unknown')}**, "
        f"{machine.get('logical_cpus')} logical CPUs"
        + (f", {phys} physical cores" if phys else "")
        + f"; {machine.get('os', '')}",
        f"- Python: {s_gil.label}"
        + (f" and free-threaded {ft_serial.label}" if ft_serial else ""),
        f"- Corpus: 20 Newsgroups, {results['corpus'].get('files', 0):,} files, "
        f"{s_gil.docs:,} documents indexed (positions off).",
        f"- Every cell was measured **{runs_n} times**, each run in a fresh "
        "process (so peak RSS is per run); the table shows the **median** wall "
        "time and its min-max spread. One warm-up build first fills the OS "
        "file cache.",
        "- Wall = clock time of `build_parallel` (map + merge). CPU = CPU time "
        "of the parent (all its threads) plus the CPU of every worker process "
        "(start-up and imports included). Peak RSS = the parent process. "
        "Merge = the serial merge alone. Speedup = serial wall / wall, on the "
        "same interpreter.",
        "- Workers: 1, 2, 4, 8 and `os.cpu_count()`. Threads/processes split "
        "the files into 2 chunks per worker.",
        "",
    ]

    # ---------------- table ----------------
    out += [
        "### Results",
        "",
        "| Python | Executor | Workers | Wall (s, median) | Wall min-max | "
        "CPU (s) | Peak RSS (MiB) | Merge (s) | Speedup |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in configs:
        out.append(
            f"| {c.label} | {c.executor} | {c.workers} | {fmt_s(c.wall)} | "
            f"{fmt_s(min(c.walls))}-{fmt_s(max(c.walls))} | {fmt_s(c.cpu)} | "
            f"{c.rss:.0f} | {fmt_s(c.merge)} | {c.speedup:.2f}x |"
        )
    out += [""]
    if len(shas) == 1:
        out += [
            f"All {len(configs)} configurations produced the same index file "
            f"(sha256 `{next(iter(shas))[:16]}...`).",
            "",
        ]
    elif shas:
        out += ["WARNING: the configurations produced different index files.", ""]

    if (DOCS / "speedup.png").exists():
        out += ["![Speedup vs workers](lab05/speedup.png)", ""]

    io = results.get("io")
    if io:
        io_med = {int(w): med(t) for w, t in io["runs"].items()}
        out += [
            f"I/O counter-benchmark: reading all {io['files']:,} files as bytes "
            "(no parsing) with a thread pool.",
            "",
            "| Threads | Wall (s, median) | Speedup |",
            "|---:|---:|---:|",
        ]
        for w in sorted(io_med):
            out.append(f"| {w} | {fmt_s(io_med[w])} | {io_med[1] / io_med[w]:.2f}x |")
        out += [""]

    if results.get("ft_error"):
        out += [
            f"Free-threaded runs: could not complete ({results['ft_error'][:200]}).",
            "",
        ]

    # ---------------- experiments ----------------
    if gil_exp:
        out += ["### Prove-it experiments", ""]
        names = ["GIL build"] + (["3.13t (no GIL)"] if ft_exp else [])
        exps = [gil_exp] + ([ft_exp] if ft_exp else [])
        out += [
            "CPU-bound `crunch()` (pure Python loop), seconds:",
            "",
            "| | " + " | ".join(names) + " |",
            "|---|" + "---:|" * len(names),
        ]
        rows = [
            ("1 call", "single_s"),
            ("2 calls, one after the other", "serial_2_s"),
            ("2 calls in 2 threads", "threads_2_s"),
            ("2 calls in 2 processes (incl. start-up)", "processes_2_s"),
        ]
        for label, key in rows:
            out.append(
                f"| {label} | " + " | ".join(fmt_s(e["cpu"][key]) for e in exps) + " |"
            )
        races = gil_exp["races"]
        out += [
            "",
            f"Lost updates: {races['threads']} threads x {races['per_thread']:,} "
            f"increments = {races['expected']:,} expected "
            "(switch interval lowered to 1 microsecond):",
            "",
            "| Shared update | " + " | ".join(f"lost, {n}" for n in names) + " |",
            "|---|" + "---:|" * len(names),
        ]
        for case in races:
            if case in ("threads", "per_thread", "expected"):
                continue
            out.append(
                f"| `{case}` | "
                + " | ".join(f"{e['races'][case]['lost']:,}" for e in exps)
                + " |"
            )
        sw = gil_exp["switch_interval"]
        sw_rows = [k for k in sw if k != "default_interval_s"]
        out += [
            "",
            "Switch interval (2 threads running `crunch`, GIL build; default "
            f"`sys.getswitchinterval()` = {sw['default_interval_s']}): "
            + ", ".join(f"{k} s -> {fmt_s(sw[k])} s" for k in sw_rows)
            + ".",
            "",
            "A lambda sent to a `ProcessPoolExecutor`: "
            f"`{gil_exp['lambda']['error']}: {gil_exp['lambda']['message']}`.",
            "",
            "Bytecode of `counter += 1` (`dis`, GIL build):",
            "",
            "```",
            gil_exp["dis"].rstrip(),
            "```",
            "",
        ]

    # ---------------- the explanation page ----------------
    t_word = (
        "did not speed up indexing at all"
        if best_t.speedup < 1.15
        else "sped indexing up only a little"
    )
    m_frac = s_gil.merge / s_gil.wall
    amdahl_p = best_p.merge / s_gil.wall
    extra_cpu = best_p.cpu - s_gil.cpu
    p_head = (
        "Why processes sped it up, and what that cost."
        if best_p.speedup > 1.1
        else "Why processes helped so little here, and what they cost."
    )
    out += [
        "### Why: the GIL, processes, pickling and Amdahl",
        "",
        "**What the GIL is.** CPython frees an object as soon as its "
        "reference count drops to zero, and those counts are changed all the "
        "time by every line of Python. The Global Interpreter Lock makes "
        "that safe: only the thread holding it runs Python bytecode; the "
        "others wait and the lock is handed over every switch interval "
        "(5 ms) or when a thread blocks on I/O. The GIL protects the "
        "interpreter's own data (reference counts, dicts, lists), **not my "
        "invariants**: `counter += 1` is four bytecodes (load, add, store, "
        "see `dis` above), and a switch between the load and the store "
        "loses an update.",
        "",
        f"**Why threads {t_word}.** Indexing is CPU-bound: reading a file "
        "takes microseconds, tokenizing and counting take almost all the "
        "time, and all of that is Python bytecode. With the GIL only one "
        f"thread runs it at a time, so {many_t.workers} threads did the same "
        "work one after another: the best threaded run reached "
        f"**{best_t.speedup:.2f}x** ({n_of(best_t.workers, 'thread')}), and "
        f"{many_t.workers} threads were "
        + ("slower" if many_t.wall > s_gil.wall else "no faster")
        + f" than serial ({fmt_s(many_t.wall)} s vs {fmt_s(s_gil.wall)} s) "
        "because of GIL hand-overs and a merge with more chunks. CPU time "
        f"stays close to wall time ({fmt_s(many_t.cpu)} s vs "
        f"{fmt_s(many_t.wall)} s): never more than one core busy.",
        "",
        f"**{p_head}** Each worker process "
        "has its own interpreter and its own GIL, so tokenizing really runs "
        f"on several cores: **{best_p.speedup:.2f}x with "
        f"{n_of(best_p.workers, 'worker')}** "
        f"({fmt_s(best_p.wall)} s instead of {fmt_s(s_gil.wall)} s). "
        f"The bill: CPU time went from {fmt_s(s_gil.cpu)} s to "
        f"{fmt_s(best_p.cpu)} s ({extra_cpu:+.2f} s), spent on starting "
        f"{best_p.workers} interpreters with `spawn` and importing findex in "
        "each, pickling every partial index back to the parent, and the "
        "bigger merge. Peak RSS of the parent rose from "
        f"{s_gil.rss:.0f} MiB to {best_p.rss:.0f} MiB because it holds all "
        "the partials and the merged index at the same time.",
        "",
        "**Pickling.** Everything crossing to a process is pickled. That is "
        "why the worker function is a module-level `def` (a lambda fails, "
        "see above: pickle stores functions by their importable name), why "
        "workers get paths (a few bytes each) instead of document texts "
        "(the whole corpus), and why they return `array('I')` postings "
        "(4 bytes per number) instead of objects.",
        "",
        "**Amdahl's law.** speedup(N) = 1 / ((1 - p) + p / N), where p is "
        "the part that runs in parallel. The merge always runs in one "
        f"thread: {fmt_s(s_gil.merge)} s = {pct(m_frac)} of the serial build. "
        f"With {n_of(best_p.workers, 'worker')} it took {fmt_s(best_p.merge)} s "
        f"({pct(best_p.merge / best_p.wall)} of that run), because more "
        "chunks mean more lists to join. Counting that merge as the serial "
        f"part ({pct(amdahl_p)} of the serial time), the speedup can never "
        f"pass **{1 / amdahl_p:.1f}x**, however many cores. Process start-up "
        "is another serial piece, which is why the curve bends away from the "
        "ideal line.",
        "",
    ]
    if ft_serial and best_ft:
        slower = ft_serial.wall / s_gil.wall - 1
        ft_t = "scaled" if best_ft.speedup > 1.3 else "still did not scale well"
        busy = best_ft.cpu > best_ft.wall * 1.2
        cores = (
            f"CPU time now grows past wall time ({fmt_s(best_ft.cpu)} s CPU in "
            f"{fmt_s(best_ft.wall)} s), so several cores really run Python at "
            "once, in one process, without pickling and without copies of "
            "the data."
            if busy
            else f"CPU time stayed close to wall time ({fmt_s(best_ft.cpu)} s "
            f"CPU in {fmt_s(best_ft.wall)} s)."
        )
        ft_races = ft_exp["races"] if ft_exp else None
        out += [
            "**What changed on 3.13t.** `sys._is_gil_enabled()` returned "
            f"**{ft_serial.gil}** in every free-threaded run. One thread is "
            + (
                f"{pct(slower)} slower than on the normal build "
                if slower > 0
                else f"{pct(-slower)} faster than on the normal build "
            )
            + f"({fmt_s(ft_serial.wall)} s vs {fmt_s(s_gil.wall)} s: 3.13t "
            "turns off the specializing interpreter and uses biased, partly "
            f"atomic reference counting). Threads {ft_t}: "
            f"**{best_ft.speedup:.2f}x with {n_of(best_ft.workers, 'thread')}**. "
            + cores,
            "",
        ]
        if ft_races and gil_exp:
            g_races = gil_exp["races"]
            lost_ft = ft_races["int += 1"]["lost"]
            lost_gil = g_races["int += 1"]["lost"]
            lost_c = ft_races["Counter[w] += 1"]["lost"]
            rcw_gil = g_races["read, call, write"]["lost"]
            locked_ok = all(
                e[k]["lost"] == 0
                for e in (g_races, ft_races)
                for k in e
                if k.endswith("with Lock")
            )
            if lost_ft or lost_c:
                found = (
                    f"Without the GIL the plain `counter += 1` lost {lost_ft:,} "
                    f"updates (normal build: {lost_gil:,}) and "
                    f"`Counter[word] += 1` lost {lost_c:,}."
                )
            else:
                found = (
                    "In these runs even 3.13t did not lose a plain `+=` "
                    "update (the race window is tiny), but nothing guarantees "
                    "that."
                )
            fix = (
                "A `threading.Lock` around the update fixed every case "
                "(0 lost) at the price of speed."
                if locked_ok
                else "WARNING: a locked case still lost updates."
            )
            out += [
                f"**Races.** {found} {fix} The normal build hides most of "
                "these races only because it rarely switches in the middle "
                "of `+=`; the read-call-write version (a function call "
                f"between reading and writing) lost {rcw_gil:,} updates even "
                "with the GIL. The "
                "index build itself has **no shared mutable state**: every "
                "worker fills its own `PartialIndex`, only the main thread "
                "merges, so nothing needed a lock and all executors give the "
                "same bytes.",
                "",
            ]

    if io:
        io_med = {int(w): med(t) for w, t in io["runs"].items()}
        best_io = max(io_med, key=lambda w: io_med[1] / io_med[w])
        out += [
            "**I/O vs CPU.** Reading files is different: while a thread waits "
            "for the disk or the OS it releases the GIL, so other threads run. "
            f"Reading every file got **{io_med[1] / io_med[best_io]:.1f}x** "
            f"faster with {best_io} threads, the same machine where threads "
            "did nothing for tokenizing. Threads for waiting, processes (or "
            "3.13t) for computing.",
            "",
        ]

    # ---------------- reflection ----------------
    out += [
        "### Reflection",
        "",
        "1. *What does the GIL lock?* The right to run bytecode in one "
        "interpreter. It exists so reference counting and built-in objects "
        "stay consistent without a lock on every object. It does not make "
        "multi-step updates of my data atomic.",
        f"2. *Why were {many_t.workers} threads no faster than serial?* "
        "CPU-bound pure Python: they took turns on one GIL.",
        "3. *8 s wall but 45 s CPU in a process run?* Several cores busy at "
        "once, plus start-up of every interpreter, imports, pickling and "
        f"unpickling (here: {fmt_s(best_p.cpu)} s CPU in "
        f"{fmt_s(best_p.wall)} s wall).",
        "4. *Why module-level functions?* Pickle sends a function as its "
        "module + name and the worker imports it; a lambda or nested "
        "function has no importable name.",
        "5. *fork vs spawn?* fork copies the parent process (fast, but copies "
        "locks and threads in whatever state they are); spawn starts a fresh "
        "interpreter that imports the main module again, so without the "
        "`__main__` guard each worker would start workers itself.",
        "6. *Amdahl with a 15% merge?* max speedup = 1 / 0.15 = 6.7x. Mine: "
        f"{pct(amdahl_p)} -> {1 / amdahl_p:.1f}x.",
        "7. *Why can 3.13t expose hidden bugs?* Threads really run at the "
        "same time, so a read-modify-write that the GIL rarely interrupted "
        "now interleaves all the time.",
        "8. *Where does `counter += 1` lose an update?* Between "
        "`LOAD_GLOBAL counter` and `STORE_GLOBAL counter`: another thread "
        "stores its value in between and this store overwrites it.",
        "9. *Threads / processes / neither?* Threads: many file reads or "
        "downloads (I/O). Processes: tokenizing and indexing (CPU). Neither: "
        "thousands of network requests, which asyncio handles in one thread "
        "(lab 06).",
        "",
        END,
    ]
    return "\n".join(out)


def main() -> None:
    section = build_section()
    text = README.read_text(encoding="utf-8")
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        text = head + section + tail
    else:
        text = text.rstrip() + "\n\n" + section + "\n"
    README.write_text(text, encoding="utf-8")
    print(f"docs/lab-reports.md: Lab 05 written ({len(section.splitlines())} lines)")


if __name__ == "__main__":
    main()
