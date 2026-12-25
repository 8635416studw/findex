"""Lab 03, M4: snippets.

Pick the place in the document where the most DIFFERENT query terms appear
close together, cut a window of +-80 characters around it, and wrap every
matched term in **double stars**.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterable

from findex.tokenize import normalize, tokenize_with_offsets

WIDTH = 80


def make_snippet(text: str, terms: Iterable[str], width: int = WIDTH) -> str:
    wanted = set(terms)
    # offsets come from the normalized text; show the original text when the
    # normalization did not change its length (almost always), else the
    # normalized one, so that the offsets always point at the right letters
    shown = text if len(normalize(text)) == len(text) else normalize(text)
    hits = [(s, e, tok) for tok, s, e in tokenize_with_offsets(text) if tok in wanted]
    if not hits:
        return _clean(shown[: 2 * width]) + ("..." if len(shown) > 2 * width else "")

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

    parts, cursor = [], lo
    for s, e, _ in hits:
        if s < lo or e > hi:
            continue
        parts.append(shown[cursor:s])
        parts.append(f"**{shown[s:e]}**")
        cursor = e
    parts.append(shown[cursor:hi])
    prefix = "..." if lo > 0 else ""
    suffix = "..." if hi < len(shown) else ""
    return prefix + _clean("".join(parts)) + suffix


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()
