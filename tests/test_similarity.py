import numpy as np
import pytest

from semantic_search.similarity import cosine_similarity


def test_identical_vectors():
    query = np.array([1.0, 0.0, 0.0])
    documents = np.array([[1.0, 0.0, 0.0]])

    scores = cosine_similarity(query, documents)

    np.testing.assert_allclose(scores, [1.0])


def test_perpendicular_vectors():
    query = np.array([1.0, 0.0])
    documents = np.array([[0.0, 1.0]])

    scores = cosine_similarity(query, documents)

    np.testing.assert_allclose(scores, [0.0], atol=1e-7)


def test_opposite_vectors():
    query = np.array([1.0, 0.0])
    documents = np.array([[-1.0, 0.0]])

    scores = cosine_similarity(query, documents)

    np.testing.assert_allclose(scores, [-1.0])


def test_multiple_document_vectors():
    query = np.array([1.0, 0.0])
    documents = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
        ]
    )

    scores = cosine_similarity(query, documents)

    np.testing.assert_allclose(scores, [1.0, 0.0, -1.0])


def test_empty_document_collection():
    query = np.array([1.0, 0.0])
    documents = np.empty((0, 2))

    scores = cosine_similarity(query, documents)

    assert scores.shape == (0,)


def test_rejects_mismatched_dimensions():
    query = np.array([1.0, 0.0])
    documents = np.array([[1.0, 0.0, 0.0]])

    with pytest.raises(ValueError):
        cosine_similarity(query, documents)


def test_rejects_invalid_query_shape():
    query = np.array([[1.0, 0.0]])
    documents = np.array([[1.0, 0.0]])

    with pytest.raises(ValueError):
        cosine_similarity(query, documents)


def test_rejects_zero_query_vector():
    query = np.array([0.0, 0.0])
    documents = np.array([[1.0, 0.0]])

    with pytest.raises(ValueError):
        cosine_similarity(query, documents)


def test_rejects_zero_document_vector():
    query = np.array([1.0, 0.0])
    documents = np.array([[0.0, 0.0]])

    with pytest.raises(ValueError):
        cosine_similarity(query, documents)


def test_rejects_non_finite_values():
    query = np.array([1.0, np.nan])
    documents = np.array([[1.0, 0.0]])

    with pytest.raises(ValueError):
        cosine_similarity(query, documents)
