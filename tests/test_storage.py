
import numpy as np
import pytest

from semantic_search.storage import VectorStore


@pytest.fixture
def sample_data():
    documents = [
        {
            "id": "doc-1",
            "text": "Python is a programming language.",
            "metadata": {"category": "programming"},
        },
        {
            "id": "doc-2",
            "text": "FastAPI is a Python web framework.",
            "metadata": {"category": "backend"},
        },
    ]

    embeddings = np.array(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ],
        dtype=np.float32,
    )

    return documents, embeddings


def test_save_and_load(tmp_path, sample_data):
    documents, embeddings = sample_data
    store = VectorStore(tmp_path)

    store.save(documents, embeddings)
    loaded_documents, loaded_embeddings = store.load()

    assert loaded_documents == documents
    np.testing.assert_array_equal(loaded_embeddings, embeddings)


def test_storage_files_are_created(tmp_path, sample_data):
    documents, embeddings = sample_data
    store = VectorStore(tmp_path)

    store.save(documents, embeddings)

    assert store.documents_path.exists()
    assert store.embeddings_path.exists()


def test_save_rejects_mismatched_counts(tmp_path, sample_data):
    documents, embeddings = sample_data
    store = VectorStore(tmp_path)

    with pytest.raises(ValueError):
        store.save(documents[:1], embeddings)


def test_save_rejects_non_2d_embeddings(tmp_path, sample_data):
    documents, _ = sample_data
    store = VectorStore(tmp_path)

    with pytest.raises(ValueError):
        store.save(documents, np.array([0.1, 0.2, 0.3]))


def test_save_rejects_documents_without_required_fields(tmp_path):
    store = VectorStore(tmp_path)
    documents = [{"text": "A document without an ID"}]
    embeddings = np.array([[0.1, 0.2, 0.3]])

    with pytest.raises(ValueError):
        store.save(documents, embeddings)


def test_load_fails_when_storage_does_not_exist(tmp_path):
    store = VectorStore(tmp_path)

    with pytest.raises(FileNotFoundError):
        store.load()
