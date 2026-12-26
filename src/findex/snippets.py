"""Lab 03, M4: snippets.

Pick the place in the document where the most DIFFERENT query terms appear
close together, cut a window of +-80 characters around it, and wrap every
matched term in **double stars**.
"""

from __future__ import annotations

import json
import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from pathlib import Path
from typing import cast

from findex.tokenize import normalize, tokenize_with_offsets

WIDTH = 80


def read_document(path: str | Path) -> str:
    """Text of a corpus file for snippets ('' if it is gone or unreadable).

    "crawl.jsonl#12" (lab 06) means: the "text" of line 12 of that file.
    """
    name = str(path)
    file_name, sep, line = name.rpartition("#")
    if sep and line.isdigit() and file_name.endswith(".jsonl"):
        return _jsonl_text(Path(file_name), int(line))
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _jsonl_text(path: Path, line_no: int) -> str:
    try:
        with path.open(encoding="utf-8", errors="replace") as f:
            for number, line in enumerate(f, start=1):
                if number == line_no:
                    record: object = json.loads(line)
                    if isinstance(record, dict):
                        text = cast(dict[str, object], record).get("text")
                        return text if isinstance(text, str) else ""
                    return ""
    except (OSError, ValueError):
        pass
    return ""


def make_snippet(text: str, terms: Iterable[str], width: int = WIDTH) -> str:
    """The snippet as one string, matches wrapped in **double stars**."""
    return join_parts(snippet_parts(text, terms, width))


def join_parts(parts: Iterable[tuple[str, bool]]) -> str:
    """(piece, is_match) pairs -> one string with **double stars**."""
    return "".join(f"**{piece}**" if hit else piece for piece, hit in parts)


def snippet_parts(
    text: str, terms: Iterable[str], width: int = WIDTH
) -> list[tuple[str, bool]]:
    """The snippet as (piece, is_match) pairs, so a UI can style the matches."""
    wanted = set(terms)
    # offsets come from the normalized text; show the original text when the
    # normalization did not change its length (almost always), else the
    # normalized one, so that the offsets always point at the right letters
    shown = text if len(normalize(text)) == len(text) else normalize(text)
    hits = [(s, e, tok) for tok, s, e in tokenize_with_offsets(text) if tok in wanted]
    if not hits:
        more = "..." if len(shown) > 2 * width else ""
        return [(_clean(shown[: 2 * width]) + more, False)]

    starts = [s for s, _, _ in hits]
    best, best_count = 0, -1
    for i, (s, _, _) in enumerate(hits):
        lo, hi = bisect_left(starts, s - width), bisect_right(starts, s + width)
        count = len({tok for _, _, tok in hits[lo:hi]})
        if count > best_count:
            best, best_count = i, count

    center = hits[best][0]
    lo = max(0, center - width)
    hi = min(len(shown), center + width)
    # do not cut words in half
    while lo > 0 and not shown[lo - 1].isspace():
        lo -= 1
    while hi < len(shown) and not shown[hi].isspace():
        hi += 1

    parts: list[tuple[str, bool]] = [("..." if lo > 0 else "", False)]
    cursor = lo
    for s, e, _ in hits:
        if s < lo or e > hi:
            continue
        parts.append((_squash(shown[cursor:s]), False))
        parts.append((shown[s:e], True))
        cursor = e
    parts.append((_squash(shown[cursor:hi]), False))
    parts.append(("..." if hi < len(shown) else "", False))
    # strip the outer whitespace of the whole snippet, drop empty pieces
    first = next(i for i, (p, h) in enumerate(parts) if p.strip() or h)
    last = max(i for i, (p, h) in enumerate(parts) if p.strip() or h)
    if not parts[first][1]:
        parts[first] = (parts[first][0].lstrip(), False)
    if not parts[last][1]:
        parts[last] = (parts[last][0].rstrip(), False)
    return [(p, h) for p, h in parts[first : last + 1] if p]


def highlight(text: str, terms: Iterable[str]) -> list[tuple[str, bool]]:
    """The WHOLE text as (piece, is_match) pairs (lab 07: the document page)."""
    wanted = set(terms)
    shown = text if len(normalize(text)) == len(text) else normalize(text)
    parts: list[tuple[str, bool]] = []
    cursor = 0
    for token, start, end in tokenize_with_offsets(text):
        if token in wanted:
            parts.append((shown[cursor:start], False))
            parts.append((shown[start:end], True))
            cursor = end
    parts.append((shown[cursor:], False))
    return [(piece, hit) for piece, hit in parts if piece]


def _squash(s: str) -> str:
    """Collapse every run of whitespace (newlines too) into one space."""
    return re.sub(r"\s+", " ", s)


def _clean(s: str) -> str:
    return _squash(s).strip()
