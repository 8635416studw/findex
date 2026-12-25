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
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

ENCODING = "utf-8"


@dataclass(frozen=True, slots=True)
class Document:
    doc_id: str
    path: Path
    text: str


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
                yield Document(doc_id=doc_id, path=path, text=text)
    except UnicodeDecodeError as exc:
        log.warning("stop reading %s: not valid %s (%s)", path, ENCODING, exc.reason)


def iter_documents(root: Path) -> Iterator[Document]:
    """Yield documents one by one from `root` (a directory or a single file)."""
    root = Path(root)
    if root.is_file():
        if root.suffix == ".jsonl":
            yield from _read_jsonl(root)
        else:
            yield from _read_txt(root, root)
        return

    if not root.is_dir():
        raise FileNotFoundError(f"corpus not found: {root}")

    # rglob is lazy too: paths are discovered as we go, not collected up front.
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix == ".txt":
            yield from _read_txt(path, root)
        elif path.suffix == ".jsonl":
            yield from _read_jsonl(path)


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
