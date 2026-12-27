"""One-off helper for lab 04: add the CI badge and the Lab 04 section to
docs/lab-reports.md without touching the results that labs 02 and 03 wrote into it.

    uv run python scripts/add_lab04_readme.py

Safe to run twice: it does nothing if the section is already there.
"""

from pathlib import Path

REPO = "https://github.com/8635416studw/findex"
BADGE = (
    f"[![CI]({REPO}/actions/workflows/ci.yml/badge.svg)]"
    f"({REPO}/actions/workflows/ci.yml)"
)

# ruff: noqa: E501  (the section below is README text, not code)
SECTION = """
---

## Lab 04: Types, Tests, Packaging and the CLI

### Install

From the release wheel (no clone needed):

```bash
uv tool install https://github.com/8635416studw/findex/releases/download/v0.4.0/findex-0.4.0-py3-none-any.whl
findex --help
```

From a clone of this repository:

```bash
uv tool install .      # puts the `findex` command on the PATH
uv build               # makes dist/findex-0.4.0-py3-none-any.whl
```

### The `findex` command

```bash
findex index data/ --out index.bin --positions       # rich progress bar
findex search index.bin '"space shuttle" (nasa OR launch)' --k 5
findex search index.bin "clipper chip" --scorer tfidf
findex search index.bin "nasa" --json > hits.jsonl   # JSON lines, pipe-friendly
findex stats index.bin --top 20                      # the lab 01 numbers
findex -v search index.bin "nasa"                    # INFO logs: timings, cache
findex -vv search index.bin "nasa"                   # DEBUG logs
```

* Results go to **stdout**. Logs, the progress bar and errors go to
  **stderr**, so `--json` output can be piped into another program untouched.
* Expected errors (a missing index file, a broken query, a file that is not
  an index) print one red line and exit with code 1, with no traceback.
* Logging is configured once, in the root command of `cli.py` (`-v` = INFO,
  `-vv` = DEBUG). The other modules only call `logging.getLogger(__name__)`.
* `[project.scripts] findex = "findex.cli:app"` in `pyproject.toml` creates the
  `findex` command when the package is installed.

### Typing

* `[tool.pyright] typeCheckingMode = "strict"` covers all of `src/findex`,
  with **0 errors**.
* `Scorer` is a `typing.Protocol`. `TfIdf` and `BM25` do not inherit from it:
  pyright checks that their `score` methods have the right signature.
* The pipeline is typed with `Iterator` / `Iterable`. Fixed sets of strings
  are `Literal` types: `Engine = Literal["merge", "set"]`,
  `ScorerName = Literal["bm25", "tfidf"]`, `Representation`, `Format`.
* `@timed` uses PEP 695 generics with a `ParamSpec`
  (`def timed[**P, R](func: Callable[P, R]) -> Callable[P, R]`), so a decorated
  function keeps its exact signature for the type checker.
* Every `# type: ignore` has a comment explaining why it is there.

### Tests

`uv run pytest` runs more than 140 tests. They cover:

* the tokenizer, parametrized, including Cyrillic, Greek, ligatures,
  combining accents and CJK;
* an index built on a small fixture corpus (`tests/conftest.py`,
  session-scoped);
* the merge algorithms, the query parser (whole trees compared, not strings),
  both scorers with the three sanity checks from lab 03, save/load in both
  formats, and the CLI through `typer.testing.CliRunner`.

There are five **Hypothesis** properties:

* `load(save(index)) == index`;
* postings are always sorted and unique;
* the merges agree with Python set operations;
* the skewed (bisect) intersection agrees with sets;
* tokens never contain spaces or start or end with `'` or `-`.

The one test that takes several seconds is marked `@pytest.mark.slow`; skip
it with `uv run pytest -m "not slow"`.

### Coverage

<!-- COVERAGE:START -->
Run `uv run python scripts/update_coverage.py` to fill this block.
<!-- COVERAGE:END -->

**What is not covered, on purpose:**

* `bench.py`, `report.py` and most of `evaluation.py`: the measurement scripts
  from labs 02 and 03. They need the full 20 Newsgroups corpus, run for
  minutes, and their output is the README tables themselves, so I run them by
  hand.
* The `main()` functions of `index.py`, `search.py` and `stats.py`: the old
  `python -m findex.…` entry points from labs 01 to 03. The same features are
  now tested through the `findex` CLI.
* `evaluation.label()`, which asks for keyboard input.
* `__main__.py`, which is just `python -m findex` → `cli.app()`.

### CI

`.github/workflows/ci.yml` runs on every push and pull request: `uv sync`,
`ruff check`, `ruff format --check`, `pyright` (strict) and `pytest` with
coverage. The badge at the top of this README shows the result.
"""


def main() -> None:
    readme = Path("docs/lab-reports.md")
    text = readme.read_text(encoding="utf-8")
    # lab 03 table fix: a bare | inside a table cell ends the cell on GitHub
    text = text.replace("`&`, `|`, `~`", "`&`, `\\|`, `~`")
    if BADGE not in text:
        text = text.replace("# findex\n", "# findex\n\n" + BADGE + "\n", 1)
    if "## Lab 04:" not in text:
        text = text.rstrip("\n") + "\n" + SECTION
    readme.write_text(text, encoding="utf-8")
    print("docs/lab-reports.md updated.")


if __name__ == "__main__":
    main()
