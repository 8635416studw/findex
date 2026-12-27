"""Run the test suite with coverage and write the numbers into docs/lab-reports.md.

    uv run python scripts/update_coverage.py

Replaces the block between <!-- COVERAGE:START --> and <!-- COVERAGE:END -->.
"""

import json
import subprocess
import sys
from pathlib import Path

START, END = "<!-- COVERAGE:START -->", "<!-- COVERAGE:END -->"


def main() -> None:
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--cov=findex",
            "--cov-report=term",
            "--cov-report=json:coverage.json",
        ],
        check=False,
    )
    if run.returncode != 0:
        sys.exit("tests failed: README not updated")

    data = json.loads(Path("coverage.json").read_text(encoding="utf-8"))
    total = data["totals"]["percent_covered"]
    rows = []
    for name, info in sorted(data["files"].items()):
        s = info["summary"]
        module = Path(name).name
        rows.append(
            f"| `{module}` | {s['num_statements']} | {s['missing_lines']} "
            f"| {s['percent_covered']:.0f}% |"
        )
    block = "\n".join(
        [
            START,
            f"**Total coverage: {total:.0f}%** (statements and branches, "
            "`uv run pytest --cov=findex`).",
            "",
            "| Module | Statements | Missed | Coverage |",
            "|---|---:|---:|---:|",
            *rows,
            END,
        ]
    )
    readme = Path("docs/lab-reports.md")
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        sys.exit("docs/lab-reports.md has no COVERAGE markers")
    readme.write_text(
        text.split(START)[0] + block + text.split(END, 1)[1], encoding="utf-8"
    )
    print(f"\ntotal coverage {total:.0f}% -> docs/lab-reports.md updated.")


if __name__ == "__main__":
    main()
