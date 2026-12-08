import numpy as np
import pytest

from semantic_search.engine import SemanticSearchEngine


class FakeEmbeddingModel:
    """Lightweight embedding model for testing."""

    embedding_dimension = 3

    def embed(self, text: str) -> np.ndarray:
        if "python" in text.lower():
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

        return np.array([0.0, 1.0, 0.0], dtype=np.float32)

    def embed_many(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed(text) for text in texts])


@pytest.fixture
def engine(tmp_path):
    return SemanticSearchEngine(
        storage_dir=tmp_path,
        embedder=FakeEmbeddingModel(),
    )


@pytest.fixture
def sample_documents():
    return [
        {
            "id": "doc-001",
            "text": "Python is a programming language.",
            "metadata": {"category": "programming"},
        },
        {
            "id": "doc-002",
            "text": "FastAPI is a Python backend framework.",
            "metadata": {"category": "backend"},
        },
        {
            "id": "doc-003",
            "text": "The weather is sunny today.",
            "metadata": {"category": "weather"},
        },
    ]


def test_index_documents(engine, sample_documents):
    count = engine.index_documents(sample_documents)

    assert count == 3
    assert len(engine.documents) == 3
    assert engine.embeddings.shape == (3, 3)


def test_search_returns_ranked_results(engine, sample_documents):
    engine.index_documents(sample_documents)

    results = engine.search("Python programming", top_k=3)

    assert len(results) == 3
    assert results[0]["id"] == "doc-001"
    assert results[0]["score"] == pytest.approx(1.0)
    assert results[0]["score"] >= results[1]["score"]


def test_search_respects_top_k(engine, sample_documents):
    engine.index_documents(sample_documents)

    results = engine.search("Python programming", top_k=2)

    assert len(results) == 2


def test_search_empty_index_returns_empty_list(engine):
    results = engine.search("Python programming")

    assert results == []


def test_index_rejects_duplicate_ids(engine):
    documents = [
        {"id": "doc-1", "text": "Python"},
        {"id": "doc-1", "text": "FastAPI"},
    ]

    with pytest.raises(ValueError, match="Duplicate"):
        engine.index_documents(documents)


def test_index_rejects_empty_documents(engine):
    with pytest.raises(ValueError):
        engine.index_documents([])


def test_search_rejects_empty_query(engine):
    with pytest.raises(ValueError):
        engine.search("   ")


def test_search_rejects_invalid_top_k(engine):
    with pytest.raises(ValueError):
        engine.search("Python", top_k=0)


def test_engine_loads_persisted_index(tmp_path, sample_documents):
    first_engine = SemanticSearchEngine(
        storage_dir=tmp_path,
        embedder=FakeEmbeddingModel(),
    )
    first_engine.index_documents(sample_documents)

    second_engine = SemanticSearchEngine(
        storage_dir=tmp_path,
        embedder=FakeEmbeddingModel(),
    )

    results = second_engine.search("Python programming")

    assert len(second_engine.documents) == 3
    assert results[0]["id"] == "doc-001"


def test_index_rejects_invalid_metadata(engine):
    documents = [
        {
            "id": "doc-1",
            "text": "Python",
            "metadata": "not a dictionary",
        }
    ]

    with pytest.raises(ValueError, match="metadata"):
        engine.index_documents(documents)
