
import numpy as np


def cosine_similarity(
    query_embedding: np.ndarray,
    document_embeddings: np.ndarray,
) -> np.ndarray:
    """
    Calculate cosine similarity between one query vector
    and multiple document vectors.

    Returns one similarity score for each document.
    """

    query = np.asarray(query_embedding, dtype=np.float32)
    documents = np.asarray(document_embeddings, dtype=np.float32)

    # Validate input dimensions.
    if query.ndim != 1:
        raise ValueError("Query embedding must be a 1-dimensional vector.")

    if documents.ndim != 2:
        raise ValueError("Document embeddings must be a 2-dimensional matrix.")

    if query.shape[0] != documents.shape[1]:
        raise ValueError(
            "Query and document embeddings must have the same dimensions."
        )

    if not np.all(np.isfinite(query)) or not np.all(np.isfinite(documents)):
        raise ValueError("Embeddings must contain only finite values.")

    # Handle an empty document collection.
    if documents.shape[0] == 0:
        return np.array([], dtype=np.float32)

    # Calculate vector magnitudes.
    query_norm = np.linalg.norm(query)
    document_norms = np.linalg.norm(documents, axis=1)

    if query_norm == 0:
        raise ValueError("Query embedding cannot be a zero vector.")

    if np.any(document_norms == 0):
        raise ValueError("Document embeddings cannot contain zero vectors.")

    # Calculate dot products between the query and all documents.
    dot_products = documents @ query

    # Calculate cosine similarity.
    scores = dot_products / (document_norms * query_norm)

    # Avoid tiny floating-point errors outside the theoretical range.
    return np.clip(scores, -1.0, 1.0)
