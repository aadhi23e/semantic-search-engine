
import numpy as np
import pytest

from semantic_search.embeddings import EmbeddingModel


@pytest.fixture(scope="module")
def embedder():
    return EmbeddingModel()


def test_embedding_dimension(embedder):
    assert embedder.embedding_dimension == 384


def test_single_embedding(embedder):
    vector = embedder.embed("Python is a programming language.")

    assert isinstance(vector, np.ndarray)
    assert vector.shape == (384,)


def test_batch_embeddings(embedder):
    texts = [
        "Python is a programming language.",
        "FastAPI builds backend applications.",
        "The weather is sunny today.",
    ]

    vectors = embedder.embed_many(texts)

    assert isinstance(vectors, np.ndarray)
    assert vectors.shape == (3, 384)


def test_empty_text(embedder):
    with pytest.raises(ValueError):
        embedder.embed("")


def test_empty_batch(embedder):
    with pytest.raises(ValueError):
        embedder.embed_many([])


def test_batch_with_empty_text(embedder):
    with pytest.raises(ValueError):
        embedder.embed_many(["Python", ""])
