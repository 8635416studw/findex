"""Lab 08: chunks, vectors and the three search modes, without the real model."""

import hashlib
import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fake_model import FakeEmbedder

from findex.corpus import Document, corpus_path, iter_paths
from findex.index import Index, build_index
from findex.parallel import build_parallel
from findex.query import QuerySyntaxError
from findex.rank import search
from findex.semantic import build, model
from findex.semantic.chunks import MODEL_READS, OVERLAP, cut, cut_index
from findex.semantic.modes import Semantic, find, fuse, understand
from findex.semantic.vectors import Vectors, load_vectors, pack, save_vectors, unpack
from findex.semantic.wordpiece import CLS, SEP, UNKNOWN, WordPiece

# ---------------- the model's tokenizer ----------------

VOCAB = "[PAD] un ##afford ##able the cat ! ' s cafe 7 ##7 — 日".split()


@pytest.fixture
def tokenizer(tmp_path: Path) -> WordPiece:
    (tmp_path / "vocab.txt").write_text("\n".join(VOCAB) + "\n", encoding="utf-8")
    return WordPiece(tmp_path / "vocab.txt")


@pytest.mark.parametrize(
    ("text", "pieces"),
    [
        ("unaffordable", ["un", "##afford", "##able"]),
        ("The CAT!", ["the", "cat", "!"]),
        ("cat's", ["cat", "'", "s"]),
        ("Café", ["cafe"]),  # accents are dropped
        ("77 7", ["7", "##7", "7"]),
        ("the—日cat", ["the", "—", "日", "cat"]),
        ("cat\x00 \x07 the", ["cat", "the"]),  # invisible characters
        ("", []),
    ],
)
def test_words_become_the_longest_known_pieces(
    tokenizer: WordPiece, text: str, pieces: list[str]
) -> None:
    assert tokenizer.encode(text) == [VOCAB.index(piece) for piece in pieces]


@pytest.mark.parametrize("word", ["dog", "undog", "the" * 40])
def test_a_word_with_an_unknown_part_is_unknown(
    tokenizer: WordPiece, word: str
) -> None:
    assert tokenizer.encode(word) == [UNKNOWN]


def test_spans_point_to_the_words(tokenizer: WordPiece) -> None:
    text = "the  unaffordable\ncat!"
    ids, spans = tokenizer.encode_with_spans(text)
    assert ids == tokenizer.encode(text)
    assert [text[a:b] for a, b in spans] == [
        "the",
        *["unaffordable"] * 3,
        *["cat!"] * 2,
    ]


# ---------------- chunks ----------------


class OneWordOnePiece:
    """Every word is one piece, and its number is the number in the word."""

    def encode(self, text: str) -> list[int]:
        return self.encode_with_spans(text)[0]

    def encode_with_spans(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids: list[int] = []
        spans: list[tuple[int, int]] = []
        at = 0
        for word in text.split():
            at = text.index(word, at)
            ids.append(int("".join(c for c in word if c.isdigit()) or 0))
            spans.append((at, at + len(word)))
            at += len(word)
        return ids, spans


def test_chunks_overlap_and_cover_the_whole_body() -> None:
    body = " ".join(f"w{i}" for i in range(1, 1001))
    text = f"From: a@b.c\nSubject: Hi\n\n{body}\n"
    chunks = list(cut("title t1 t2", text, OneWordOnePiece()))  # type: ignore[arg-type]
    room = MODEL_READS - 2 - 3  # [CLS], [SEP] and the three words of the title
    seen: list[int] = []
    for ids, start, end in chunks:
        assert len(ids) <= MODEL_READS - 2
        assert ids[:3] == [0, 1, 2]  # the title stands first in every chunk
        words = [int(word[1:]) for word in text[start:end].split()]
        assert words == ids[3:]  # start and end are characters of the document
        seen += words[OVERLAP:] if seen else words
    assert seen == list(range(1, 1001))
    assert len(chunks) == -(-(1000 - OVERLAP) // (room - OVERLAP))


def test_a_short_or_empty_document_is_one_chunk() -> None:
    tokenizer: Any = OneWordOnePiece()
    assert list(cut("t", "w1 w2", tokenizer)) == [([0, 1, 2], 0, 5)]
    assert list(cut("t", "", tokenizer)) == [([0], 0, 0)]


def test_pictures_in_a_post_are_not_text() -> None:
    picture = "\n".join("M" + "8V]T(&%M" * 7 + "8V]T" for _ in range(200))
    text = f"look: w1\n\n{picture}\n\nw2 done {'x' * 60} w3"
    chunks = list(cut("t", text, OneWordOnePiece()))  # type: ignore[arg-type]
    assert [ids for ids, _, _ in chunks] == [[0, 0, 1, 2, 0, 3]]
    assert text[chunks[0][1] : chunks[0][2]].endswith("w3")  # places still fit


def test_cut_index_keeps_the_order_of_the_documents(small_index: Index) -> None:
    calls: list[int] = []
    chunks = cut_index(
        small_index,
        OneWordOnePiece(),  # type: ignore[arg-type]
        lambda: calls.append(1),
    )
    assert chunks.where[:, 0].tolist() == list(range(small_index.num_docs))
    assert len(calls) == small_index.num_docs == len(chunks)
    assert sum(len(chunks[i]) for i in range(len(chunks))) == len(chunks.pieces)


# ---------------- embedding all chunks ----------------


class Counting:
    """Embeds chunk [n] as a unit vector in direction n; can break down."""

    def __init__(self, fail_at: int | None = None) -> None:
        self.done: list[int] = []
        self.fail_at = fail_at

    def embed(self, pieces: Any) -> np.ndarray[Any, Any]:
        number = int(pieces[-1])
        if number == self.fail_at:
            raise RuntimeError("power cut")
        self.done.append(number)
        return np.eye(1, model.DIMENSIONS, number, dtype=np.float32)[0]


def numbered_chunks(tmp_path: Path, n: int) -> Any:
    for i in range(n):
        (tmp_path / f"{i:03}.txt").write_text(f"w{i}", encoding="utf-8")
    documents = (
        Document(p.name, p, p.read_text(encoding="utf-8"))
        for p in sorted(tmp_path.glob("*.txt"))
    )
    return cut_index(build_index(documents, "array"), OneWordOnePiece())  # type: ignore[arg-type]


def test_interrupted_embedding_goes_on_where_it_stopped(tmp_path: Path) -> None:
    chunks = numbered_chunks(tmp_path, 200)
    folder = tmp_path / "model"
    broken: Any = Counting(fail_at=100)
    with pytest.raises(RuntimeError, match="power cut"):
        build.embed_chunks(chunks, broken, folder, threads=2)
    assert 0 < len(broken.done) < 200
    assert len(list(folder.glob("*.part"))) == 1

    healthy: Any = Counting()
    ticks: list[int] = []
    rows = build.embed_chunks(chunks, healthy, folder, 2, ticks.append)
    assert sorted(broken.done + healthy.done) == list(range(200))  # nothing twice
    assert ticks[0] == len(broken.done)
    assert sum(ticks) == 200
    assert rows.argmax(axis=1).tolist() == list(range(200))
    assert not list(folder.glob("*.part"))


def test_row_that_was_cut_off_is_made_again(tmp_path: Path) -> None:
    chunks = numbered_chunks(tmp_path, 40)
    folder = tmp_path / "model"
    broken: Any = Counting(fail_at=20)
    with pytest.raises(RuntimeError, match="power cut"):
        build.embed_chunks(chunks, broken, folder, threads=1)

    (part_file,) = folder.glob("*.part")
    rows = np.fromfile(part_file, np.float32).reshape(40, -1)
    rows[3] /= 2  # as if only a part of it had reached the disk
    rows.tofile(part_file)

    healthy: Any = Counting()
    result = build.embed_chunks(chunks, healthy, folder, threads=1)
    missing = [i for i in range(40) if i == 3 or i not in broken.done]
    assert sorted(healthy.done) == missing
    assert result.argmax(axis=1).tolist() == list(range(40))
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1)


# ---------------- vectors ----------------


def random_vectors(rng: np.random.Generator, docs: int) -> Vectors:
    where = [(d, i * 10, i * 10 + 9) for d in range(docs) for i in range(d % 4 + 1)]
    matrix = rng.normal(size=(len(where), 16)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return Vectors(matrix, np.array(where, dtype=np.int32), "test")


def test_nearest_is_the_best_chunk_of_every_document() -> None:
    rng = np.random.default_rng(8)
    vectors = random_vectors(rng, 60)
    query = vectors.matrix[37]
    found = vectors.nearest(query, 10)

    best: dict[int, tuple[float, int]] = {}  # the same with a plain loop
    for row, (doc_id, _, _) in enumerate(vectors.where.tolist()):
        score = float(vectors.matrix[row] @ query)
        if doc_id not in best or score > best[doc_id][0]:
            best[doc_id] = (score, row)
    expected = sorted(best, key=lambda d: -best[d][0])[:10]
    assert [m.doc_id for m in found] == expected
    for match in found:
        score, row = best[match.doc_id]
        assert match.similarity == pytest.approx(score, abs=1e-6)
        assert (match.start, match.end) == tuple(vectors.where[row, 1:].tolist())
    assert found[0].similarity == pytest.approx(1.0)


def test_nearest_without_the_documents_that_are_ruled_out() -> None:
    vectors = random_vectors(np.random.default_rng(1), 12)
    ruled_out = np.ones(12, dtype=np.bool_)
    ruled_out[[3, 7]] = False
    found = vectors.nearest(vectors.matrix[0], 10, ruled_out)
    assert sorted(m.doc_id for m in found) == [3, 7]
    assert vectors.nearest(vectors.matrix[0], 10, np.ones(12, dtype=np.bool_)) == []


def test_vectors_and_chunks_have_to_fit() -> None:
    with pytest.raises(ValueError, match="2 vectors but 1 chunks"):
        Vectors(np.eye(2, dtype=np.float32), np.zeros((1, 3), dtype=np.int32), "m")


def test_vector_files_round_trip(
    small_index: Index, semantic: Semantic, tmp_path: Path
) -> None:
    index_path = tmp_path / "index.bin"
    save_vectors(semantic.vectors, small_index, index_path)
    assert (tmp_path / "index.vectors.npy").is_file()
    loaded = load_vectors(small_index, index_path)
    assert loaded.model == "fake"
    assert loaded.matrix.dtype == np.float32
    np.testing.assert_array_equal(loaded.matrix, semantic.vectors.matrix)
    np.testing.assert_array_equal(loaded.where, semantic.vectors.where)

    other = build_index([Document("0", Path("0.txt"), "another corpus")], "array")
    with pytest.raises(ValueError, match="another index"):
        load_vectors(other, index_path)


def test_packed_vectors_find_their_documents_in_another_order(
    corpus_dir: Path, small_index: Index, semantic: Semantic, tmp_path: Path
) -> None:
    packed = tmp_path / "folder" / "small.npz"
    pack(semantic.vectors, small_index, packed)
    paths = sorted(iter_paths(corpus_dir), reverse=True)[1:]  # one file is missing
    other, _ = build_parallel(paths, "serial", positions=True)
    vectors = unpack(packed, other)
    assert vectors.docs.tolist() == list(range(5))
    assert np.linalg.norm(vectors.matrix, axis=1) == pytest.approx(1.0)
    before = {corpus_path(m.path): d for d, m in small_index.doc_meta.items()}
    for doc_id, meta in other.doc_meta.items():
        original = semantic.vectors.matrix[before[corpus_path(meta.path)]]
        assert float(vectors.matrix[doc_id] @ original) > 0.999


# ---------------- search by meaning, and both ----------------


def titles(index: Index, hits: list[Any]) -> list[str]:
    return [index.doc_meta[hit.doc_id].title for hit in hits]


def test_semantic_search_finds_words_that_are_not_there(
    small_index: Index, semantic: Semantic
) -> None:
    assert "vehicle" not in small_index
    assert find(small_index, "vehicle", "keyword") == (0, [])
    total, hits = find(small_index, "vehicle", "semantic", k=2, semantic=semantic)
    assert total == 6  # every document has a similarity
    assert set(titles(small_index, hits)) == {"Engine oil", "Tires"}
    assert [hit.semantic_rank for hit in hits] == [1, 2]
    assert hits[0].score >= hits[1].score
    assert hits[0].passage is not None


def test_not_is_a_filter_in_every_mode(small_index: Index, semantic: Semantic) -> None:
    for mode in ("keyword", "semantic", "hybrid"):
        _, hits = find(small_index, "car NOT oil", mode, semantic=semantic)
        assert "Tires" in titles(small_index, hits)
        assert "Engine oil" not in titles(small_index, hits)


def test_operators_are_not_shown_to_the_model(small_index: Index) -> None:
    text, ruled_out = understand(small_index, '"space shuttle" OR nasa')
    assert text == "space shuttle nasa"
    assert ruled_out is not None and not ruled_out.any()
    # a question stays as it was typed, brackets and all
    assert understand(small_index, "Why is it cold? :(") == ("Why is it cold? :(", None)
    with pytest.raises(QuerySyntaxError, match="not after NOT"):
        understand(small_index, "NOT car")


def test_fuse_adds_one_over_sixty_plus_rank() -> None:
    fused = fuse([10, 20, 30], [30, 40])
    assert [doc_id for doc_id, _, _ in fused] == [30, 10, 20, 40]
    scores = {doc_id: score for doc_id, score, _ in fused}
    assert scores[30] == pytest.approx(1 / 63 + 1 / 61)
    assert scores[10] == pytest.approx(1 / 61)
    assert {doc_id: places for doc_id, _, places in fused} == {
        10: (1, None),
        20: (2, None),
        30: (3, 1),
        40: (None, 2),
    }


def test_hybrid_search_uses_both_lists(small_index: Index, semantic: Semantic) -> None:
    _, hits = find(small_index, "shuttle", "hybrid", semantic=semantic)
    by_words = [r.doc_id for r in search(small_index, "shuttle")]
    in_both = [hit for hit in hits if hit.keyword_rank is not None]
    assert {hit.doc_id for hit in in_both} == set(by_words)
    assert hits[0].doc_id == by_words[0]
    assert (hits[0].keyword_rank, hits[0].semantic_rank) == (1, 1)
    assert hits[0].score == pytest.approx(2 / 61)
    # words the corpus does not have: only the meaning is left
    _, hits = find(small_index, "rocket", "hybrid", semantic=semantic)
    assert all(hit.keyword_rank is None for hit in hits)
    assert titles(small_index, hits)[0] == "Shuttle launch"


def test_skip_gives_the_next_page(small_index: Index, semantic: Semantic) -> None:
    for mode in ("keyword", "semantic", "hybrid"):
        query = "space OR nasa OR car"
        total, whole = find(small_index, query, mode, None, 10, semantic)
        paged = [
            hit
            for skip in range(0, 8, 2)
            for hit in find(small_index, query, mode, None, 2, semantic, skip)[1]
        ]
        assert paged == whole
        assert total == len(whole)


def test_modes_need_vectors(small_index: Index) -> None:
    with pytest.raises(ValueError, match="findex embed"):
        find(small_index, "car", "semantic")


def test_the_fake_model_was_asked(small_index: Index, semantic: Semantic) -> None:
    assert isinstance(semantic.embedder, FakeEmbedder)
    find(small_index, "car (oil OR tires)", "semantic", semantic=semantic)
    assert semantic.embedder.asked[-1] == "car oil tires"


# ---------------- downloading and running the model ----------------


@pytest.fixture
def tiny_model(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, bytes]]:
    """download() with a "server" that holds one file."""
    served = {"https://x.test/vocab.txt": b"a\nb\n"}
    good = hashlib.sha256(b"a\nb\n").hexdigest()
    files = {"vocab.txt": model.ModelFile("https://x.test/vocab.txt", 4, good)}
    monkeypatch.setitem(model.MODELS, "tiny", files)

    def fake_urlopen(request: Any, timeout: float) -> io.BytesIO:
        return io.BytesIO(served[request.full_url])

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    yield served


def test_download_once(tiny_model: dict[str, bytes], tmp_path: Path) -> None:
    said: list[str] = []
    folder = model.download("tiny", tmp_path, said.append)
    assert (folder / "vocab.txt").read_bytes() == b"a\nb\n"
    assert len(said) == 1
    tiny_model.clear()  # the server is gone, and nobody asks it again
    assert model.download("tiny", tmp_path, said.append) == folder
    assert len(said) == 1


def test_a_changed_file_is_refused(
    tiny_model: dict[str, bytes], tmp_path: Path
) -> None:
    tiny_model["https://x.test/vocab.txt"] = b"evil"
    with pytest.raises(ValueError, match="not the expected file"):
        model.download("tiny", tmp_path, print)
    assert not list((tmp_path / "tiny").iterdir())


def test_unknown_model_is_named(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="all-MiniLM-L6-v2"):
        model.download("gpt-99", tmp_path)


def test_embed_is_mean_pooling_to_length_one(monkeypatch: pytest.MonkeyPatch) -> None:
    class Session:
        def run(self, _: None, inputs: dict[str, Any]) -> list[Any]:
            ids = inputs["input_ids"]
            assert ids.dtype == np.int64
            assert ids.tolist() == [[CLS, 7, 8, SEP]]
            assert inputs["attention_mask"].tolist() == [[1, 1, 1, 1]]
            # one vector per piece: (3, 0), (3, 0), (3, 8), (3, 8)
            return [np.array([[[3, 0], [3, 0], [3, 8], [3, 8]]], dtype=np.float32)]

    embedder = object.__new__(model.Embedder)
    embedder._session = Session()
    vector = embedder.embed([7, 8])
    np.testing.assert_allclose(vector, [0.6, 0.8], rtol=1e-6)  # the mean is (3, 4)
