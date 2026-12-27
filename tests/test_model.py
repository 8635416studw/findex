"""The real embedding model. Skipped until `findex embed` has downloaded it."""

import numpy as np
import pytest

from findex.semantic.model import Embedder, model_folder

FOLDER = model_folder()
pytestmark = pytest.mark.skipif(
    not (FOLDER / "model.onnx").is_file(), reason="the model is not downloaded"
)


@pytest.fixture(scope="module")
def embedder() -> Embedder:
    return Embedder(FOLDER)


def test_vectors_have_length_one(embedder: Embedder) -> None:
    vector = embedder.embed_text("Does anybody know a good dentist?")
    assert vector.shape == (384,)
    assert vector.dtype == np.float32
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


def test_meaning_beats_shared_words(embedder: Embedder) -> None:
    cat, feline, market = (
        embedder.embed_text(text)
        for text in (
            "the cat sat on the mat",
            "a feline rested on the rug",
            "the stock market fell",
        )
    )
    # "cat" and "market" share the word "the", "cat" and "feline" share "on the"
    assert cat @ feline > 0.45
    assert cat @ market < 0.25
    assert feline @ market < 0.25


def test_same_vectors_as_the_original_library(embedder: Embedder) -> None:
    """The first numbers that the full-precision model gives for "hello world"
    (also the reference value in the tests of fastembed). The 8-bit model rounds,
    so they are close, not equal; a wrong tokenizer or pooling is far off."""
    reference = np.array([-0.0345, 0.0310, 0.0067, 0.0261, -0.0394])
    vector = embedder.embed_text("hello world")
    np.testing.assert_allclose(vector[:5], reference, atol=0.025)


def test_a_long_text_is_cut_to_what_the_model_reads(embedder: Embedder) -> None:
    long = "word " * 5000
    np.testing.assert_array_equal(
        embedder.embed_text(long), embedder.embed_text("word " * 254)
    )


def test_a_repeated_question_is_not_computed_again(embedder: Embedder) -> None:
    first = embedder.embed_query("where can I buy a used car")
    assert embedder.embed_query("where can I buy a used car") is first
