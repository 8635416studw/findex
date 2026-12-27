"""A Usenet post: header lines ("Name: value"), an empty line, the body.

The document page (lab 07) shows the two parts separately, and the embeddings
(lab 08) need the body without the addresses and message ids above it.
"""

from __future__ import annotations

import re

_HEADER = re.compile(r"([A-Z][A-Za-z-]*):\s+(\S.*)")
SHOWN_HEADERS = ("From", "Date", "Organization", "Summary", "Keywords")


def body_start(text: str) -> int:
    """Where the first line of the body begins."""
    start = _header_length(text)
    while start < len(text) and text[start] == "\n":
        start += 1
    return start


def _header_length(text: str) -> int:
    """Characters in the header lines. 0 if the text does not start with any."""
    lines = text.split("\n")
    end = next((i for i, line in enumerate(lines) if not line.strip()), len(lines))
    headers = 0
    for line in lines[:end]:
        if _HEADER.fullmatch(line.strip()) is not None:
            headers += 1
        elif not line[0].isspace():  # a continuation line starts with a space
            return 0
    if not headers:
        return 0
    return min(len(text), sum(len(line) + 1 for line in lines[:end]))


def split_post(text: str) -> tuple[list[tuple[str, str]], str]:
    """The header lines worth showing, and the body.

    A text that does not start with "Name: value" lines is all body.
    """
    start = body_start(text)
    shown: list[tuple[str, str]] = []
    for line in text[:start].split("\n"):
        match = _HEADER.fullmatch(line.strip())
        if match is not None and match.group(1) in SHOWN_HEADERS:
            shown.append((match.group(1), match.group(2)))
    return shown, text[start:].strip("\n")
