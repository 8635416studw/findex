"""The embedding model: a text goes in, 384 numbers come out.

all-MiniLM-L6-v2 is a small neural network (22 million weights) trained so that
texts with a similar meaning get vectors that point in a similar direction.

The usual way to run it is `sentence-transformers`, which needs PyTorch, and
PyTorch alone wants more memory than the 512 MB of the server this project runs
on. ONNX Runtime executes the same network without PyTorch, so this file does by
hand the three steps that sentence-transformers does around it:

    1. WordPiece: text -> numbers (wordpiece.py)
    2. the network: one vector of 384 numbers per piece
    3. mean pooling: the average of those vectors, scaled to length 1

The model file is the 8-bit version from the authors' own repository: 23 MB
instead of 90. Its rounding depends on everything in the batch, so texts go
through one by one; the same text then always gives the same vector.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from findex.semantic.wordpiece import CLS, SEP, WordPiece

DIMENSIONS = 384
MODEL_ROOT = Path("data/models")
CACHED_QUERIES = 256


@dataclass(frozen=True, slots=True)
class ModelFile:
    url: str
    size: int
    sha256: str


# a fixed revision: the same bytes today and in a year
_MINILM = (
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/"
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
)
MODELS: dict[str, dict[str, ModelFile]] = {
    "all-MiniLM-L6-v2": {
        "model.onnx": ModelFile(
            _MINILM + "onnx/model_quint8_avx2.onnx",
            23_046_789,
            "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
        ),
        "vocab.txt": ModelFile(
            _MINILM + "vocab.txt",
            231_508,
            "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
        ),
    }
}
DEFAULT_MODEL = "all-MiniLM-L6-v2"


def model_folder(name: str = DEFAULT_MODEL, root: Path = MODEL_ROOT) -> Path:
    return root / name


def download(
    name: str = DEFAULT_MODEL,
    root: Path = MODEL_ROOT,
    say: Callable[[str], None] = print,
) -> Path:
    """Fetch the files that are missing. Every file is checked before it is used."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, known: {', '.join(MODELS)}")
    folder = model_folder(name, root)
    folder.mkdir(parents=True, exist_ok=True)
    for file_name, wanted in MODELS[name].items():
        target = folder / file_name
        if target.is_file() and target.stat().st_size == wanted.size:
            continue
        say(f"downloading {wanted.url} ({wanted.size / 1e6:.1f} MB)")
        request = urllib.request.Request(wanted.url, headers={"User-Agent": "findex"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data: bytes = response.read()
        if hashlib.sha256(data).hexdigest() != wanted.sha256:
            raise ValueError(f"{wanted.url}: not the expected file, nothing saved")
        part = target.with_suffix(".part")
        part.write_bytes(data)
        part.replace(target)  # a half-written file never gets the real name
    return folder


class Embedder:
    """Thread-safe: ONNX Runtime releases the GIL while the network runs."""

    def __init__(self, folder: Path) -> None:
        self.tokenizer = WordPiece(folder / "vocab.txt")
        # imported here: keyword search has to work without this package
        ort: Any = importlib.import_module("onnxruntime")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1  # one text = one thread; see build.py
        options.inter_op_num_threads = 1
        self._session: Any = ort.InferenceSession(
            str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.embed_query = functools.lru_cache(maxsize=CACHED_QUERIES)(self.embed_text)

    def embed(self, pieces: ArrayLike) -> NDArray[np.float32]:
        """The unit vector of one chunk."""
        ids = np.hstack(([CLS], pieces, [SEP])).astype(np.int64)[None, :]
        per_piece: NDArray[np.float32] = self._session.run(
            None,
            {
                "input_ids": ids,
                "attention_mask": np.ones_like(ids),
                "token_type_ids": np.zeros_like(ids),
            },
        )[0][0]
        mean = per_piece.mean(axis=0)
        return mean / np.linalg.norm(mean)

    def embed_text(self, text: str) -> NDArray[np.float32]:
        return self.embed(self.tokenizer.encode(text)[:254])
