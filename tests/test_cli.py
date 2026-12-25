"""The `findex` command, run in-process with typer's CliRunner."""

import json
from pathlib import Path

from typer.testing import CliRunner

from findex.cli import app

runner = CliRunner()


def test_help_lists_the_three_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("index", "search", "stats"):
        assert command in result.stdout


def test_index_command_builds_a_file(corpus_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "index.bin"
    result = runner.invoke(
        app, ["index", str(corpus_dir), "--out", str(out), "--positions"]
    )
    assert result.exit_code == 0, result.output
    assert out.is_file()
    assert "Indexed" in result.stdout


def test_index_command_with_limit(corpus_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "index.bin"
    result = runner.invoke(
        app, ["index", str(corpus_dir), "--out", str(out), "--limit", "2"]
    )
    assert result.exit_code == 0, result.output
    stats = runner.invoke(app, ["stats", str(out)])
    assert stats.exit_code == 0, stats.output


def test_search_json_lines_are_clean_data(index_file: Path) -> None:
    result = runner.invoke(app, ["search", str(index_file), "shuttle", "--json"])
    assert result.exit_code == 0, result.output
    records = [json.loads(line) for line in result.stdout.splitlines()]
    assert [r["rank"] for r in records] == list(range(1, len(records) + 1))
    assert records[0]["title"] == "Shuttle launch"
    assert "shuttle" in records[0]["snippet"].lower()


def test_search_with_phrase_and_scorer(index_file: Path) -> None:
    result = runner.invoke(
        app,
        [
            "search",
            str(index_file),
            '"space shuttle" (nasa OR launch)',
            "--scorer",
            "tfidf",
            "--k",
            "3",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    titles = [json.loads(line)["title"] for line in result.stdout.splitlines()]
    assert titles == ["Shuttle launch"]


def test_search_table_output(index_file: Path) -> None:
    result = runner.invoke(app, ["search", str(index_file), "car"])
    assert result.exit_code == 0, result.output
    assert "Score" in result.stdout


def test_verbose_logs_go_to_stderr_not_stdout(index_file: Path) -> None:
    result = runner.invoke(app, ["-v", "search", str(index_file), "shuttle", "--json"])
    assert result.exit_code == 0, result.output
    assert "search took" in result.stderr
    for line in result.stdout.splitlines():
        json.loads(line)  # stdout holds nothing but JSON


def test_stats_command(index_file: Path) -> None:
    result = runner.invoke(app, ["stats", str(index_file), "--top", "5"])
    assert result.exit_code == 0, result.output
    assert "Documents" in result.stdout


def test_missing_index_is_one_clear_line(tmp_path: Path) -> None:
    result = runner.invoke(app, ["search", str(tmp_path / "nope.bin"), "shuttle"])
    assert result.exit_code == 1
    assert "index file not found" in result.stderr
    assert "Traceback" not in result.output


def test_bad_query_is_one_clear_line(index_file: Path) -> None:
    result = runner.invoke(app, ["search", str(index_file), "shuttle OR"])
    assert result.exit_code == 1
    assert "bad query" in result.stderr
    assert "Traceback" not in result.output


def test_file_that_is_not_an_index(tmp_path: Path) -> None:
    fake = tmp_path / "fake.bin"
    fake.write_text("hello, I am not an index", encoding="utf-8")
    result = runner.invoke(app, ["search", str(fake), "shuttle"])
    assert result.exit_code == 1
    assert "cannot search" in result.stderr


def test_missing_corpus(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["index", str(tmp_path / "nothing"), "--out", str(tmp_path / "i.bin")]
    )
    assert result.exit_code == 1
    assert "corpus not found" in result.stderr
