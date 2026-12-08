import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Generate text embeddings using a pretrained model."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.model_name = model_name

        project_root = Path(__file__).resolve().parents[2]
        local_model_path = project_root / "models" / "all-MiniLM-L6-v2"

        # Prefer the project-local model when it is available.
        if local_model_path.is_dir():
            model_source = str(local_model_path)
            logger.info("Loading model from local directory: %s", local_model_path)
        else:
            model_source = model_name
            logger.info(
                "Loading model from Hugging Face cache or repository: %s", model_name
            )

        self.model = SentenceTransformer(model_source)
        self.embedding_dimension = self.model.get_embedding_dimension()

    def embed(self, text: str) -> np.ndarray:
        """Convert a single text into an embedding vector."""

        if not text.strip():
            raise ValueError("Text cannot be empty.")

        return self.model.encode(text, convert_to_numpy=True)

    def embed_many(self, texts: Sequence[str]) -> np.ndarray:
        """Convert multiple texts into embedding vectors."""

        if not texts:
            raise ValueError("Text collection cannot be empty.")

        if any(not text.strip() for text in texts):
            raise ValueError("Texts cannot contain empty strings.")

        return self.model.encode(
            list(texts),
            convert_to_numpy=True,
            show_progress_bar=True,
        )
