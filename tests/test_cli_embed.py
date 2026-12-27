"""Lab 08: `findex embed` and `findex search --mode`, with a fake model."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from fake_model import FakeModel
from typer.testing import CliRunner

from findex import cli
from findex.semantic import modes

runner = CliRunner()


@pytest.fixture
def index_path(
    index_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """A copy of the index, and a model that is neither downloaded nor real."""
    path = tmp_path / "index.bin"
    shutil.copy(index_file, path)
    monkeypatch.setattr(cli, "download", lambda name, root, say: tmp_path / name)
    monkeypatch.setattr(cli, "MODEL_ROOT", tmp_path / "models")
    monkeypatch.setattr(cli, "Embedder", FakeModel)
    monkeypatch.setattr(modes, "Embedder", FakeModel)
    return path


def one_line(output: str) -> str:
    """rich breaks lines at the width of the terminal, and paths differ in length."""
    return " ".join(output.split())


def titles(stdout: str) -> list[str]:
    return [json.loads(line)["title"] for line in stdout.splitlines()]


def test_embed_then_search_by_meaning(index_path: Path, tmp_path: Path) -> None:
    packed = tmp_path / "small.npz"
    result = runner.invoke(
        cli.app, ["embed", str(index_path), "--threads", "1", "--pack", str(packed)]
    )
    assert result.exit_code == 0, result.output
    assert "6 chunks of 6 documents" in one_line(result.stdout)
    matrix = np.load(tmp_path / "index.vectors.npy")
    assert (matrix.shape, matrix.dtype) == ((6, 384), np.float32)

    found = runner.invoke(
        cli.app,
        ["search", str(index_path), "vehicle", "--mode", "semantic", "-k", "2"]
        + ["--json"],
    )
    assert found.exit_code == 0, found.output
    assert set(titles(found.stdout)) == {"Engine oil", "Tires"}

    # the small copy gives the same result, without running the model
    for file in tmp_path.glob("index.*.npy"):
        file.unlink()
    again = runner.invoke(cli.app, ["embed", str(index_path), "--unpack", str(packed)])
    assert again.exit_code == 0, again.output
    table = runner.invoke(
        cli.app, ["search", str(index_path), "car", "--mode", "hybrid"]
    )
    assert table.exit_code == 0, table.output
    assert "hybrid" in table.stdout


def test_search_by_meaning_without_vectors_is_one_clear_line(index_path: Path) -> None:
    result = runner.invoke(
        cli.app, ["search", str(index_path), "car", "--mode", "semantic"]
    )
    assert result.exit_code == 1
    assert "findex embed" in one_line(result.stderr)
    assert "Traceback" not in result.output


def test_embed_without_an_index(tmp_path: Path) -> None:
    result = runner.invoke(cli.app, ["embed", str(tmp_path / "none.bin")])
    assert result.exit_code == 1
    assert "index file not found" in one_line(result.stderr)


def test_embed_with_an_unknown_model(index_file: Path) -> None:
    result = runner.invoke(cli.app, ["embed", str(index_file), "--model", "gpt-99"])
    assert result.exit_code == 1
    assert "unknown model" in one_line(result.stderr)
