"""Lab 08: all postings of an index in one NumPy array.

    table: term -> (where it starts, number of documents, number of positions)
    data:  int32 [ ids of term 1 | tfs | positions | ids of term 2 | tfs | ... ]

This is the data block of the lab 02 index file, kept as it is. Lab 02 cut it
into three small arrays per term while loading: 574,962 objects for the 20
Newsgroups index, and a query then used six of them. Here a term is cut out only
when somebody asks for it, and the pieces are views: a pointer into the block and
a length, no copy. The block does not even have to be in memory (np.memmap): the
operating system reads the pages of the file that a query touches.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Ints = NDArray[np.int32]


@dataclass(frozen=True, slots=True, eq=False)
class PostingsBlock(Mapping[str, tuple[Ints, ...]]):
    """Read-only: term -> (doc_ids, tfs, positions). The third array is empty if
    the index was built without positions."""

    table: dict[str, tuple[int, int, int]]
    data: Ints

    def __getitem__(self, term: str) -> tuple[Ints, Ints, Ints]:
        at, n, n_positions = self.table[term]
        data = self.data
        tfs_at, positions_at = at + n, at + 2 * n
        return (
            data[at:tfs_at],
            data[tfs_at:positions_at],
            data[positions_at : positions_at + n_positions],
        )

    def __iter__(self) -> Iterator[str]:
        return iter(self.table)

    def __len__(self) -> int:
        return len(self.table)

    def __contains__(self, term: object) -> bool:
        return term in self.table


def found_in[T: np.integer[Any]](
    values: NDArray[T], ordered: NDArray[T]
) -> NDArray[np.bool_]:
    """For every value: is it in `ordered` (sorted)? One binary search each, in C."""
    if not len(ordered):
        return np.zeros(len(values), dtype=np.bool_)
    at = np.searchsorted(ordered, values)
    at[at == len(ordered)] = 0  # past the end: any place will do, it is not equal
    return ordered[at] == values
