"""M1: a lazy stream of documents.

`iter_documents` is a generator: it opens ONE file at a time, yields one
Document and only then moves on. The whole corpus is never in memory.

Supported inputs:
  * a directory  -> every *.txt file (recursively, via Path.rglob)
                    and every *.jsonl file inside it
  * a .txt file  -> one document
  * a .jsonl file -> one document per line: {"id": ..., "text": ...}

Files that are not valid UTF-8 are logged and skipped, not crashed on.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

ENCODING = "utf-8"


@dataclass(frozen=True, slots=True)
class Document:
    doc_id: str
    path: Path
    text: str
    line: int | None = None  # line number inside a .jsonl file
    title: str | None = None  # a .jsonl record may carry its own title

    @property
    def location(self) -> str:
        """Where to find the text again: a file, or "file.jsonl#<line>"."""
        return str(self.path) if self.line is None else f"{self.path}#{self.line}"


def _read_txt(path: Path, root: Path) -> Iterator[Document]:
    try:
        text = path.read_text(encoding=ENCODING)
    except UnicodeDecodeError as exc:
        log.warning("skip %s: not valid %s (%s)", path, ENCODING, exc.reason)
        return
    except OSError as exc:
        log.warning("skip %s: cannot read (%s)", path, exc)
        return
    doc_id = path.relative_to(root).as_posix() if path != root else path.name
    yield Document(doc_id=doc_id, path=path, text=text)


def _read_jsonl(path: Path) -> Iterator[Document]:
    try:
        # Iterating a file object reads it lazily, line by line.
        with path.open(encoding=ENCODING) as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    text = record["text"]
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    log.warning("skip %s:%d: bad record (%s)", path, line_no, exc)
                    continue
                doc_id = str(record.get("id", f"{path.name}:{line_no}"))
                title = record.get("title")
                yield Document(
                    doc_id=doc_id,
                    path=path,
                    text=text,
                    line=line_no,
                    title=title if isinstance(title, str) and title else None,
                )
    except UnicodeDecodeError as exc:
        log.warning("stop reading %s: not valid %s (%s)", path, ENCODING, exc.reason)


def iter_paths(root: Path) -> Iterator[Path]:
    """Yield the corpus files under `root` in the order they are indexed.

    Lab 05: the parallel build splits THIS list of paths into chunks, so the
    order here decides the doc_ids, exactly as in iter_documents.
    """
    root = Path(root)
    if root.is_file():
        yield root
        return
    if not root.is_dir():
        raise FileNotFoundError(f"corpus not found: {root}")
    # rglob is lazy too: paths are discovered as we go, not collected up front.
    for path in root.rglob("*"):
        if path.suffix in (".txt", ".jsonl") and path.is_file():
            yield path


def documents_from_paths(
    paths: Iterable[Path], root: Path | None = None
) -> Iterator[Document]:
    """Read the given files one at a time (.jsonl -> many documents each).

    `root` only shapes Document.doc_id (path relative to it); without a root
    the file name is used. The index never looks at doc_id.
    """
    for path in paths:
        if path.suffix == ".jsonl":
            yield from _read_jsonl(path)
        else:
            yield from _read_txt(path, path if root is None else root)


def iter_documents(root: Path) -> Iterator[Document]:
    """Yield documents one by one from `root` (a directory or a single file)."""
    root = Path(root)
    yield from documents_from_paths(iter_paths(root), root)


def corpus_path(path: str) -> str:
    """Same spelling on Windows and Linux: forward slashes, from 'data/' on."""
    path = path.replace("\\", "/")
    at = path.find("data/")
    return path[at:] if at >= 0 else path


def count_files(root: Path) -> int | None:
    """How many .txt files iter_documents will open (for a progress bar).

    None when the count is unknown in advance (a .jsonl file holds many
    documents, one per line).
    """
    root = Path(root)
    if root.is_file():
        return None if root.suffix == ".jsonl" else 1
    total = 0
    for path in root.rglob("*"):
        if path.suffix == ".jsonl":
            return None
        if path.suffix == ".txt" and path.is_file():
            total += 1
    return total
