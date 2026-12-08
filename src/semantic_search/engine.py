from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .embeddings import EmbeddingModel
from .similarity import cosine_similarity
from .storage import VectorStore


class SemanticSearchEngine:
    """Coordinate document indexing, storage, and semantic search."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        storage_dir: str | Path = "data/index",
        embedder: EmbeddingModel | None = None,
    ) -> None:
        self.embedder = embedder or EmbeddingModel(model_name)
        self.store = VectorStore(storage_dir)

        self.documents: list[dict[str, Any]] = []
        self.embeddings = np.empty(
            (0, self.embedder.embedding_dimension),
            dtype=np.float32,
        )

        self._load_existing_index()

    def _load_existing_index(self) -> None:
        """Load an existing index when both storage files are available."""

        documents_exist = self.store.documents_path.exists()
        embeddings_exist = self.store.embeddings_path.exists()

        if documents_exist != embeddings_exist:
            raise ValueError("Incomplete vector store: one storage file is missing.")

        if not documents_exist:
            return

        documents, embeddings = self.store.load()

        if embeddings.shape[1] != self.embedder.embedding_dimension:
            raise ValueError(
                "Stored embedding dimension does not match the model dimension."
            )

        self.documents = documents
        self.embeddings = embeddings

    def index_documents(
        self,
        documents: Sequence[dict[str, Any]],
    ) -> int:
        """
        Generate embeddings and persist a collection of documents.

        This replaces the existing index.
        """

        if not documents:
            raise ValueError("Document collection cannot be empty.")

        normalized_documents: list[dict[str, Any]] = []
        document_ids: set[str] = set()

        for document in documents:
            document_id = document.get("id")
            text = document.get("text")
            metadata = document.get("metadata", {})

            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError("Each document must have a valid string ID.")

            if document_id in document_ids:
                raise ValueError(f"Duplicate document ID: {document_id}")

            if not isinstance(text, str) or not text.strip():
                raise ValueError("Each document must have non-empty text.")

            if not isinstance(metadata, dict):
                raise ValueError("Document metadata must be a dictionary.")

            document_ids.add(document_id)

            normalized_documents.append(
                {
                    "id": document_id,
                    "text": text,
                    "metadata": metadata,
                }
            )

        texts = [document["text"] for document in normalized_documents]
        embeddings = self.embedder.embed_many(texts)

        if embeddings.ndim != 2:
            raise ValueError("Embedding model must return a 2D matrix.")

        if embeddings.shape != (
            len(normalized_documents),
            self.embedder.embedding_dimension,
        ):
            raise ValueError("Embedding model returned an unexpected shape.")

        # Persist first; update in-memory state only after saving succeeds.
        self.store.save(normalized_documents, embeddings)

        self.documents = normalized_documents
        self.embeddings = embeddings

        return len(self.documents)

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Return the top-k documents ranked by cosine similarity."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        if not self.documents:
            return []

        query_embedding = self.embedder.embed(query)

        scores = cosine_similarity(
            query_embedding,
            self.embeddings,
        )

        # ranked_indices = np.argsort(-scores)[:top_k]
        ranked_indices = np.argsort(-scores, kind="stable")[:top_k]

        results = []

        for index in ranked_indices:
            document = self.documents[int(index)]

            results.append(
                {
                    **document,
                    "score": float(scores[index]),
                }
            )

        return results
