import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


class VectorStore:
    """Persist document records and their embedding vectors."""

    def __init__(self, storage_dir: str | Path = "data/index") -> None:
        self.storage_dir = Path(storage_dir)
        self.documents_path = self.storage_dir / "documents.json"
        self.embeddings_path = self.storage_dir / "embeddings.npz"

    def save(
        self,
        documents: Sequence[dict[str, Any]],
        embeddings: np.ndarray,
    ) -> None:
        """Save document records and their corresponding vectors."""

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2-dimensional array.")

        if len(documents) != embeddings.shape[0]:
            raise ValueError(
                "The number of documents must match the number of embeddings."
            )

        for document in documents:
            if not document.get("id") or not document.get("text"):
                raise ValueError("Each document must contain an id and text.")

        self.storage_dir.mkdir(parents=True, exist_ok=True)

        with self.documents_path.open("w", encoding="utf-8") as file:
            json.dump(list(documents), file, indent=4, ensure_ascii=False)

        np.savez_compressed(
            self.embeddings_path,
            embeddings=embeddings,
        )

    def load(self) -> tuple[list[dict[str, Any]], np.ndarray]:
        """Load document records and their corresponding vectors."""

        if not self.documents_path.exists() or not self.embeddings_path.exists():
            raise FileNotFoundError("Vector store has not been created yet.")

        with self.documents_path.open("r", encoding="utf-8") as file:
            documents = json.load(file)

        with np.load(self.embeddings_path, allow_pickle=False) as data:
            embeddings = data["embeddings"]

        if len(documents) != embeddings.shape[0]:
            raise ValueError(
                "Stored document count does not match the embedding count."
            )

        return documents, embeddings
