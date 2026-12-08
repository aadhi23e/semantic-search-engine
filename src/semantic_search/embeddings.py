
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Generate text embeddings using a pretrained model."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.model_name = model_name

        self.model = SentenceTransformer(model_name)

        self.embedding_dimension = self.model.get_sentence_embedding_dimension()

    def embed(self, text: str) -> np.ndarray:
        """Convert a single text into an embedding vector."""

        if not text.strip():
            raise ValueError("Text cannot be empty.")

        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
        )

        return embedding

    def embed_many(self, texts: Sequence[str]) -> np.ndarray:
        """Convert multiple texts into embedding vectors."""

        if not texts:
            raise ValueError("Text collection cannot be empty.")

        if any(not text.strip() for text in texts):
            raise ValueError("Texts cannot contain empty strings.")

        embeddings = self.model.encode(
            list(texts),
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        return embeddings
