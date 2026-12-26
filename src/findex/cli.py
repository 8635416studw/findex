"""Lab 04: the `findex` command line (typer + rich).

    findex index data/ --out index.bin --positions     # progress bar
    findex search index.bin '"space shuttle" launch'    # rich table
    findex search index.bin "nasa" --json > hits.jsonl  # JSON lines on stdout
    findex stats index.bin
    findex serve --port 8000 --workers 1                # lab 07: API + web page
    findex -v search ...    # INFO logs (timings, cache)  -> stderr
    findex -vv search ...   # DEBUG logs                  -> stderr

Results go to stdout, every diagnostic (logs, progress bar, errors) goes to
stderr, so `findex search ... --json | other-tool` only ever sees the data.
Expected problems (missing file, bad query) print one red line and exit with
code 1 instead of a traceback.

Logging is configured once, here, in the root callback. Every other module
only does `log = logging.getLogger(__name__)` and never configures anything.

No `from __future__ import annotations` in this file: typer reads the
annotations at runtime to build the command line options.
"""

import asyncio
import heapq
import json
import logging
import os
import pickle
import traceback
from enum import StrEnum
from operator import itemgetter
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.live import Live
from rich.logging import RichHandler
from rich.markup import escape
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.text import Text

from findex.corpus import iter_paths
from findex.crawler import CrawlStats, CrawlSummary, canonicalize, crawl_to_file
from findex.index import Index, open_index
from findex.parallel import (
    DEFAULT_EXECUTOR,
    ExecutorName,
    IndexBuildError,
    build_parallel,
)
from findex.query import QuerySyntaxError, parse
from findex.rank import BM25, Scorer, SearchResult, TfIdf, search
from findex.snippets import read_document, snippet_parts
from findex.store import save

log = logging.getLogger(__name__)

app = typer.Typer(
    name="findex",
    help="findex: a small search engine over a text corpus.",
    no_args_is_help=True,
    add_completion=False,
)

# rich looks up sys.stdout / sys.stderr every time it writes, so these also
# work inside typer's CliRunner, which swaps the streams during a test
console = Console()
err_console = Console(stderr=True)

READ_ERRORS = (OSError, ValueError, TypeError, EOFError, pickle.UnpicklingError)


class ScorerChoice(StrEnum):
    bm25 = "bm25"
    tfidf = "tfidf"


SCORERS: dict[ScorerChoice, Scorer] = {
    ScorerChoice.bm25: BM25(),
    ScorerChoice.tfidf: TfIdf(),
}


# ---------------- logging: configured once, here ----------------


class _LogState:
    handler: logging.Handler | None = None


def configure_logging(verbosity: int) -> None:
    """0 -> WARNING, 1 (-v) -> INFO, 2+ (-vv) -> DEBUG. Output: stderr."""
    if verbosity <= 0:
        level = logging.WARNING
    elif verbosity == 1:
        level = logging.INFO
    else:
        level = logging.DEBUG
    root = logging.getLogger()
    if _LogState.handler is not None:  # calling twice must not double the output
        root.removeHandler(_LogState.handler)
    handler = RichHandler(
        console=err_console, show_time=False, show_path=False, markup=False
    )
    handler.setLevel(level)
    root.addHandler(handler)
    root.setLevel(level)
    _LogState.handler = handler


def fail(message: str) -> NoReturn:
    """An expected error: one clear line on stderr, exit code 1, no traceback."""
    err_console.print(f"[bold red]error:[/] {escape(message)}")
    raise typer.Exit(code=1)


@app.callback()
def main(
    verbose: Annotated[
        int,
        typer.Option(
            "--verbose", "-v", count=True, help="-v: INFO logs, -vv: DEBUG logs."
        ),
    ] = 0,
) -> None:
    """findex: a small search engine over a text corpus."""
    configure_logging(verbose)


# ---------------- findex index ----------------


class ExecutorChoice(StrEnum):
    serial = "serial"
    threads = "threads"
    processes = "processes"


EXECUTOR_NAMES: dict[ExecutorChoice, ExecutorName] = {
    ExecutorChoice.serial: "serial",
    ExecutorChoice.threads: "threads",
    ExecutorChoice.processes: "processes",
}
DEFAULT_EXECUTOR_CHOICE = ExecutorChoice(DEFAULT_EXECUTOR)


def _print_worker_failure(exc: IndexBuildError) -> NoReturn:
    """Show the worker's own traceback, then the usual one-line error."""
    cause = exc.__cause__
    if cause is not None:
        trace = "".join(traceback.format_exception(cause))
        err_console.print(Text(trace.rstrip(), style="dim"))
    fail(str(exc))


@app.command("index")
def index_command(
    corpus: Annotated[
        Path, typer.Argument(help="Corpus: a directory of .txt files or a .jsonl file.")
    ],
    out: Annotated[Path, typer.Option("--out", "-o", help="Where to save the index.")],
    positions: Annotated[
        bool, typer.Option("--positions", help="Store word positions (for phrases).")
    ] = False,
    limit: Annotated[
        int,
        typer.Option("--limit", min=0, help="Only the first N files (0 = all)."),
    ] = 0,
    workers: Annotated[
        int,
        typer.Option(
            "--workers", "-w", min=0, help="Parallel workers (0 = os.cpu_count())."
        ),
    ] = 0,
    executor: Annotated[
        ExecutorChoice,
        typer.Option("--executor", case_sensitive=False, help="How to run workers."),
    ] = DEFAULT_EXECUTOR_CHOICE,
) -> None:
    """Build the index from a corpus and save it."""
    if not corpus.exists():
        fail(f"corpus not found: {corpus}")
    paths = list(iter_paths(corpus))
    if limit:
        paths = paths[:limit]

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=err_console,
    ) as progress:
        task = progress.add_task(f"indexing ({executor.value})", total=len(paths))
        try:
            index, stats = build_parallel(
                paths,
                EXECUTOR_NAMES[executor],
                workers,
                positions,
                progress=lambda n: progress.advance(task, n),
            )
        except IndexBuildError as exc:
            progress.stop()
            _print_worker_failure(exc)
        progress.update(task, completed=len(paths))

    try:
        fmt = save(index, out)
    except OSError as exc:
        fail(f"cannot write {out}: {exc.strerror or exc}")
    log.info("saved %s in %s format", out, fmt)
    console.print(
        f"Indexed [bold]{index.num_docs:,}[/] documents, "
        f"[bold]{len(index):,}[/] terms -> [bold]{escape(str(out))}[/] "
        f"({stats.executor}, {stats.workers} workers, "
        f"{stats.map_s + stats.merge_s:.1f} s)"
    )


# ---------------- findex crawl (lab 06) ----------------


def _crawl_table(stats: CrawlStats, max_pages: int) -> Table:
    table = Table(title="findex crawl", show_header=False)
    table.add_column("What")
    table.add_column("Value", justify="right")
    table.add_row("Pages", f"{stats.pages:,} / {max_pages:,}")
    table.add_row("Pages per second", f"{stats.pages_per_second:.1f}")
    table.add_row("Requests in flight", f"{stats.in_flight}")
    table.add_row("Errors", f"{stats.errors}")
    table.add_row("Queue depth", f"{stats.queued:,}")
    table.add_row("Retries", f"{stats.retries}")
    table.add_row("Blocked by robots.txt", f"{stats.robots_blocked}")
    table.add_row("Elapsed", f"{stats.elapsed:.1f} s")
    return table


@app.command("crawl")
def crawl_command(
    seed: Annotated[str, typer.Argument(help="Start URL (http or https).")],
    max_pages: Annotated[
        int, typer.Option("--max-pages", min=1, help="Stop after this many pages.")
    ] = 500,
    concurrency: Annotated[
        int, typer.Option("--concurrency", "-c", min=1, help="Requests at once.")
    ] = 10,
    per_host: Annotated[
        int, typer.Option("--per-host", min=1, help="Requests at once per host.")
    ] = 2,
    delay: Annotated[
        float,
        typer.Option("--delay", min=0.0, help="Seconds between requests to a host."),
    ] = 0.25,
    timeout: Annotated[
        float, typer.Option("--timeout", min=0.1, help="Seconds per attempt.")
    ] = 10.0,
    out: Annotated[
        Path, typer.Option("--out", "-o", help="JSONL file for the pages.")
    ] = Path("data/crawl.jsonl"),
    log_file: Annotated[Path, typer.Option("--log", help="Per-URL status log.")] = Path(
        "crawl.log"
    ),
    allow: Annotated[
        list[str] | None,
        typer.Option(
            "--allow", help="Allowed domain (repeat it; default: the seed's)."
        ),
    ] = None,
    debug: Annotated[
        bool, typer.Option("--debug", help="asyncio debug mode: report blocking.")
    ] = False,
    quiet: Annotated[
        bool, typer.Option("--quiet", "-q", help="No live display.")
    ] = False,
) -> None:
    """Crawl a site politely into a JSONL file that `findex index` reads."""
    if canonicalize(seed) is None:
        fail(f"not an http(s) URL: {seed}")

    def run(live: Live | None) -> CrawlSummary:
        def show(stats: CrawlStats) -> None:
            if live is not None:
                live.update(_crawl_table(stats, max_pages), refresh=True)

        return asyncio.run(
            crawl_to_file(
                [seed],
                out,
                log_file,
                max_pages=max_pages,
                concurrency=concurrency,
                per_host=per_host,
                delay=delay,
                timeout=timeout,
                allowed_domains=allow or None,
                on_progress=show if live is not None else None,
            ),
            debug=debug,
        )

    try:
        if quiet:
            summary = run(None)
        else:
            with Live(
                _crawl_table(CrawlStats(), max_pages),
                console=err_console,
                auto_refresh=False,
                redirect_stdout=False,
                redirect_stderr=False,
            ) as live:
                summary = run(live)
    except OSError as exc:
        fail(f"cannot write {out} or {log_file}: {exc}")
    console.print(
        f"Crawled [bold]{summary.pages:,}[/] pages in {summary.wall_s:.1f} s "
        f"({summary.pages_per_second:.1f} pages/s), {summary.errors} errors, "
        f"{summary.retries} retries -> [bold]{escape(str(out))}[/], "
        f"log: {escape(str(log_file))}"
    )
    if debug:
        console.print(
            f"asyncio debug: event loop blocked {summary.slow_callbacks} times"
        )
    console.print(f"Next: findex index {escape(str(out))} --out crawl.bin")


# ---------------- findex search ----------------


def _snippet_text(path: str, terms: list[str]) -> Text:
    text = Text()
    for piece, hit in snippet_parts(read_document(path), terms):
        text.append(piece, style="bold yellow" if hit else None)
    return text


@app.command("search")
def search_command(
    index_path: Annotated[
        Path, typer.Argument(metavar="INDEX", help="Index file from `findex index`.")
    ],
    query: Annotated[
        str, typer.Argument(help='Query, e.g. "space shuttle" (nasa OR esa) NOT moon')
    ],
    k: Annotated[int, typer.Option("--k", "-k", min=1, help="How many results.")] = 10,
    scorer: Annotated[
        ScorerChoice, typer.Option("--scorer", case_sensitive=False, help="Ranking.")
    ] = ScorerChoice.bm25,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print JSON lines to stdout.")
    ] = False,
) -> None:
    """Ranked search with snippets."""
    try:
        tree = parse(query)
    except QuerySyntaxError as exc:
        fail(f"bad query: {exc}")
    if not index_path.is_file():
        fail(f"index file not found: {index_path}")

    try:
        with open_index(index_path) as index:
            results = search(index, query, SCORERS[scorer], k)
            matches = len(index.matching_ids(query))
            paths = {r.doc_id: index.doc_meta[r.doc_id].path for r in results}
    except READ_ERRORS as exc:
        fail(f"cannot search {index_path}: {exc}")

    terms = tree.positive_terms()
    if as_json:
        for rank, r in enumerate(results, start=1):
            parts = snippet_parts(read_document(paths[r.doc_id]), terms)
            record = {
                "rank": rank,
                "doc_id": r.doc_id,
                "score": round(r.score, 6),
                "title": r.title,
                "path": paths[r.doc_id],
                "snippet": "".join(p for p, _ in parts),
            }
            typer.echo(json.dumps(record))
        return

    _print_results(query, scorer, matches, results, paths, terms)


def _print_results(
    query: str,
    scorer: ScorerChoice,
    matches: int,
    results: list[SearchResult],
    paths: dict[int, str],
    terms: list[str],
) -> None:
    table = Table(title=f"{escape(query)}  ({scorer.value}, {matches:,} matches)")
    table.add_column("#", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Doc", justify="right")
    table.add_column("Title")
    table.add_column("Snippet")
    for rank, r in enumerate(results, start=1):
        table.add_row(
            str(rank),
            f"{r.score:.2f}",
            str(r.doc_id),
            Text(r.title),
            _snippet_text(paths[r.doc_id], terms),
        )
    console.print(table)


# ---------------- findex stats ----------------


def _file_size(path: Path) -> str:
    size = float(path.stat().st_size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size} B"


def corpus_numbers(index: Index) -> dict[str, str]:
    tokens = sum(index.doc_lengths.values())
    return {
        "Documents": f"{index.num_docs:,}",
        "Tokens": f"{tokens:,}",
        "Vocabulary": f"{len(index):,}",
        "Postings": f"{index.n_postings():,}",
        "Average document length": f"{index.avg_doc_length:.1f} tokens",
        "Positions stored": "yes" if index.has_positions else "no",
    }


@app.command("stats")
def stats_command(
    index_path: Annotated[
        Path, typer.Argument(metavar="INDEX", help="Index file from `findex index`.")
    ],
    top: Annotated[
        int, typer.Option("--top", min=0, help="How many frequent terms to show.")
    ] = 20,
) -> None:
    """Corpus statistics (the lab 01 numbers) from a saved index."""
    if not index_path.is_file():
        fail(f"index file not found: {index_path}")
    try:
        with open_index(index_path) as index:
            numbers = corpus_numbers(index)
            frequency = {term: sum(index.tfs(term)) for term in index}
    except READ_ERRORS as exc:
        fail(f"cannot read {index_path}: {exc}")
    numbers["Index file"] = f"{index_path} ({_file_size(index_path)})"

    summary = Table(title="Corpus", show_header=False)
    summary.add_column("What")
    summary.add_column("Value", justify="right")
    for name, value in numbers.items():
        summary.add_row(name, escape(value))
    console.print(summary)

    if top:
        terms = Table(title=f"Top {top} terms")
        terms.add_column("#", justify="right")
        terms.add_column("Term")
        terms.add_column("Count", justify="right")
        best = heapq.nlargest(top, frequency.items(), key=itemgetter(1))
        for rank, (term, count) in enumerate(best, start=1):
            terms.add_row(str(rank), Text(term), f"{count:,}")
        console.print(terms)


# ---------------- findex serve (lab 07) ----------------


@app.command("serve")
def serve_command(
    port: Annotated[
        int | None,
        typer.Option(
            "--port", min=1, max=65535, help="Port (default: $PORT, else 8000)."
        ),
    ] = None,
    workers: Annotated[
        int, typer.Option("--workers", min=1, help="Server processes.")
    ] = 1,
    host: Annotated[
        str, typer.Option("--host", help="0.0.0.0 = reachable from other machines.")
    ] = "127.0.0.1",
    index_path: Annotated[
        Path | None,
        typer.Option("--index", help="Index file (default: $INDEX_PATH)."),
    ] = None,
) -> None:
    """Serve the search API and the web page (settings: see .env.example)."""
    # imported here: the other commands should not wait for the web framework
    import uvicorn
    from pydantic import ValidationError

    from findex.web.logs import log_config
    from findex.web.settings import get_settings

    if index_path is not None:
        # through the environment, because every worker process reads it again
        os.environ["INDEX_PATH"] = str(index_path)
    get_settings.cache_clear()
    try:
        settings = get_settings()
    except ValidationError as exc:
        problems = [
            f"{'.'.join(map(str, e['loc'])).upper()}: {e['msg']}" for e in exc.errors()
        ]
        fail("bad configuration: " + "; ".join(problems))
    # with several workers a missing file would be found by each of them, and
    # the supervisor would restart them forever; one clear line is better
    if not settings.index_path.is_file():
        fail(f"index file not found: {settings.index_path} (INDEX_PATH)")

    uvicorn.run(
        "findex.web:app",
        host=host,
        port=port or settings.port,
        workers=workers,
        log_config=log_config(settings.log_level),
        access_log=False,  # findex.web writes its own line, with the request id
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    app()
