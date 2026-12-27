"""Lab 08, M1: where does the time go? Three profilers, three commands.

    python scripts/profile_lab08.py before --src data/lab08/before/src \\
        --index data/lab08/before.bin
    python scripts/profile_lab08.py after --src src --index data/lab08/index.bin

`before` runs the lab 07 code (a git worktree of the tag lab-07), `after` this
code. What is profiled:

    index     findex index, in one process (a profiler of the parent would only
              see it waiting for its workers)
    search    findex search, one 3-term query, as typed in a terminal
    searches  125 searches in one process, as in the web service

and with what:

    cProfile  counts every call. Exact counts, but every Python call gets slower,
              so functions with many small calls look worse than they are
    py-spy    looks at the running process from outside 200 times a second.
              Almost no overhead: this is the real time, and the flame graph
    Scalene   samples too, and says how much of a function's time was Python
              bytecode and how much was native code (C)

Writes docs/lab08/<name>.json and docs/lab08/<name>-<target>.svg (flame graphs).
A profiler that does not work on this machine is skipped, and the report says so.
Every share is a part of the whole run: `own` without the functions that were
called, `with_callees` with them.
"""

from __future__ import annotations

import argparse
import json
import os
import pstats
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs" / "lab08"
WORK = ROOT / "data" / "lab08"
QUERY = "space shuttle launch"
RATE = 200  # py-spy samples per second
TOP = 12
TIMEOUT = 600

Json = dict[str, Any]


def targets(index: Path) -> dict[str, list[str]]:
    """What to run after `python`."""
    corpus, out = ROOT / "data" / "20news", WORK / "profiled.bin"
    build = ["index", str(corpus), "--out", str(out), "--positions"]
    many = str(ROOT / "scripts" / "searches_lab08.py")
    return {
        "index": ["-m", "findex", *build, "--executor", "serial"],
        "search": ["-m", "findex", "search", str(index), QUERY],
        "searches": [many, str(index)],
    }


def environment(src: Path) -> dict[str, str]:
    env = dict(os.environ)
    others = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    others = [p for p in others if Path(p).resolve() != ROOT / "src"]
    env["PYTHONPATH"] = os.pathsep.join([str(src), *others])
    env["PYTHONUTF8"] = "1"
    return env


def run(cmd: list[str], env: dict[str, str]) -> float:
    """Run a command quietly, return its wall time, raise if it failed."""
    started = time.perf_counter()
    done = subprocess.run(
        cmd,
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=TIMEOUT,
        check=False,
    )
    seconds = time.perf_counter() - started
    if done.returncode != 0:
        tail = (done.stdout + done.stderr).strip()[-1500:]
        raise RuntimeError(f"{Path(cmd[0]).name} ended with {done.returncode}:\n{tail}")
    return seconds


def short(path: str) -> str:
    """'C:\\\\x\\\\src\\\\findex\\\\store.py' -> 'findex/store.py'"""
    parts = re.split(r"[\\/]", path)
    if "findex" in parts:
        parts = parts[len(parts) - 1 - parts[::-1].index("findex") :]
        return "/".join(parts)
    return parts[-1]


# ---------------- cProfile ----------------


def with_cprofile(program: list[str], env: dict[str, str]) -> list[Json]:
    """`built_in` is the time in functions written in C that this function called
    itself: a rough Python/native split for a machine without Scalene."""
    out = WORK / "cprofile.prof"
    run([sys.executable, "-m", "cProfile", "-o", str(out), *program], env)
    stats: Any = pstats.Stats(str(out))
    total: float = stats.total_tt
    built_in: Counter[tuple[str, int, str]] = Counter()
    for (file, _, _), (*_, callers) in stats.stats.items():
        if file == "~":  # where pstats puts everything that has no Python file
            for caller, (_, _, own, _) in callers.items():
                built_in[caller] += own
    rows = [
        {
            "function": key[2],
            "file": short(key[0]),
            "calls": calls,
            "own": own / total,
            "built_in": built_in[key] / total,
            "with_callees": cumulative / total,
        }
        for key, (_, calls, own, cumulative, _) in stats.stats.items()
    ]
    return sorted(rows, key=lambda r: -r["own"])[:TOP]


# ---------------- py-spy ----------------


def real_python(env: dict[str, str]) -> tuple[str, dict[str, str]]:
    """The interpreter itself, not the small python.exe of a virtual environment.

    On Windows that one only starts the real interpreter as a child process, and
    py-spy would look at the wrong process. multiprocessing has the same problem
    and solves it like this: start the real one and tell it whose child it is.
    """
    base = getattr(sys, "_base_executable", sys.executable)
    if sys.platform == "win32" and base and Path(base) != Path(sys.executable):
        return base, {**env, "__PYVENV_LAUNCHER__": sys.executable}
    return sys.executable, env


def with_pyspy(program: list[str], env: dict[str, str], svg: Path) -> Json:
    """The flame graph, and the share of every function in the samples.

    A sample is a list of functions, each called by the one before. Only the last
    one was running at that moment: the sample is *its own* time. For the others
    it counts as time with callees, the width of their bar in the flame graph.
    """
    pyspy = shutil.which("py-spy")
    if pyspy is None:
        raise RuntimeError("py-spy is not installed")
    python, env = real_python(env)
    raw = WORK / "pyspy.txt"
    options = ["--rate", str(RATE), "--function"]
    for output, output_format in ((svg, "flamegraph"), (raw, "raw")):
        output.unlink(missing_ok=True)
        cmd = [pyspy, "record", *options, "--format", output_format]
        cmd += ["--output", str(output), "--", python, *program]
        run(cmd, env)
        if not output.is_file() or not output.stat().st_size:
            raise RuntimeError(f"py-spy wrote no {output.name}")
    rename(svg)
    own: Counter[tuple[str, str]] = Counter()
    wide: Counter[tuple[str, str]] = Counter()
    samples = 0
    for line in raw.read_text(encoding="utf-8", errors="replace").splitlines():
        stack, _, count = line.rpartition(" ")  # main (a.py:1);f (b.py:2) 17
        frames = [
            (short(frame[2]), frame[1])
            for part in stack.split(";")
            if (frame := re.fullmatch(r"(.+?) \((.+):\d+\)", part)) is not None
        ]
        samples += int(count)
        if frames:
            own[frames[-1]] += int(count)
        wide.update(dict.fromkeys(frames, int(count)))  # once, also in recursion
    rows = [
        {
            "function": function,
            "file": file,
            "own": count / samples,
            "with_callees": wide[file, function] / samples,
        }
        for (file, function), count in own.most_common(TOP)
    ]
    widest = [
        {"function": function, "file": file, "with_callees": count / samples}
        for (file, function), count in wide.most_common()
        if file.startswith("findex/") and not file.startswith("findex/cli")
    ]
    return {"samples": samples, "functions": rows, "widest": widest[:TOP]}


def rename(svg: Path) -> None:
    """py-spy uses its whole command line as the title, with the folders of this
    computer in it. The picture goes into a public repository, so: a short one."""
    title = f"findex {svg.stem}, {RATE} samples per second"
    text = svg.read_text(encoding="utf-8")
    text = re.sub(r'(<text id="title"[^>]*>)[^<]*', rf"\g<1>{title}", text)
    svg.write_text(text.replace(str(Path.home()), "~"), encoding="utf-8")


# ---------------- Scalene ----------------


def with_scalene(program: list[str], env: dict[str, str], src: Path) -> list[Json]:
    out = WORK / "scalene.json"
    out.unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "scalene", "run", "--cpu-only", "--no-stacks"]
    cmd += ["--program-path", str(src / "findex"), "-o", str(out)]
    # what stands after --- belongs to the program: `-m findex --- search ...`
    head = 2 if program[0] == "-m" else 1
    run([*cmd, *program[:head], "---", *program[head:]], env)
    report: Json = json.loads(out.read_text(encoding="utf-8"))
    rows: list[Json] = []
    for file, content in report["files"].items():
        for function in content.get("functions", []):
            row = {
                "function": function["line"].strip(),
                "file": short(file),
                "python": function["n_cpu_percent_python"] / 100,
                "native": function["n_cpu_percent_c"] / 100,
                "system": function["n_sys_percent"] / 100,
            }
            row["own"] = row["python"] + row["native"] + row["system"]
            rows.append(row)
    if not rows:
        raise RuntimeError("Scalene saw no function of findex")
    return sorted(rows, key=lambda r: -r["own"])[:TOP]


# ---------------- all of it ----------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 08 profiles")
    parser.add_argument("name", choices=("before", "after"))
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    args = parser.parse_args()
    DOCS.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    src: Path = args.src.resolve()
    env = environment(src)

    report: Json = {"query": QUERY, "rate": RATE, "targets": {}, "skipped": []}
    for target, program in targets(args.index.resolve()).items():
        print(f"{args.name}: {target} ...", flush=True)
        entry: Json = {}
        # three times without any profiler: how long does it really take?
        plain = [run([sys.executable, *program], env) for _ in range(3)]
        entry["seconds"] = sorted(plain)[1]
        entry["cprofile"] = with_cprofile(program, env)
        svg = DOCS / f"{args.name}-{target}.svg"
        for tool, profile in (
            ("pyspy", lambda p=program, s=svg: with_pyspy(p, env, s)),
            ("scalene", lambda p=program: with_scalene(p, env, src)),
        ):
            try:
                entry[tool] = profile()
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                print(f"  {tool} did not work here: {exc}", flush=True)
                report["skipped"].append({"tool": tool, "target": target})
            except subprocess.TimeoutExpired:
                print(f"  {tool} took too long and was stopped", flush=True)
                report["skipped"].append({"tool": tool, "target": target})
        report["targets"][target] = entry
        best = entry["pyspy"]["functions"] if "pyspy" in entry else entry["cprofile"]
        for row in best[:3]:
            print(f"  {row['own']:5.0%}  {row['function']}  ({row['file']})")
    path = DOCS / f"{args.name}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
