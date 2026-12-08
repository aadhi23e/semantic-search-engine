
# Semantic Search Engine — Project Summary

## Project Information

- Project ID: AI-04
- Project Name: Semantic Search Engine
- Repository: ai-04-semantic-search-engine
- Difficulty: Easy
- Estimated Duration: 2–3 hours
- Language: Python 3.14
- Category: AI Engineering / Information Retrieval
- Version: 1.0.0
- Status: Initial Implementation Complete

## Overview

A lightweight, Python-based semantic search engine that
converts text documents into numerical vector representations
using pretrained Hugging Face embedding models.

The system stores document information and embedding vectors
locally, then retrieves semantically relevant documents using
cosine similarity.

Unlike traditional keyword-based search, semantic search
focuses on contextual meaning rather than exact word matches.

The project implements the fundamental components of a
vector-based retrieval system without depending on a dedicated
vector database.

## Key Features

- Hugging Face pretrained embedding model integration.
- Text-to-vector conversion using Sentence Transformers.
- 384-dimensional embeddings using all-MiniLM-L6-v2.
- Project-local model loading with Hugging Face cache fallback.
- Persistent document storage using JSON.
- Compressed numerical vector storage using NumPy NPZ.
- NumPy-based cosine similarity calculation.
- Top-K ranked document retrieval.
- Automatic loading of previously stored indexes.
- Modular and reusable Python architecture.
- Dependency injection for easier component testing.
- Automated test suite using Pytest.
- Code quality checks using Ruff.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.14 | Core application |
| Sentence Transformers | Embedding generation |
| Hugging Face | Pretrained embedding model |
| all-MiniLM-L6-v2 | Text embedding model |
| NumPy | Vector operations and similarity |
| JSON | Document and metadata storage |
| NPZ | Persistent embedding storage |
| Pytest | Automated testing |
| Ruff | Linting and code formatting |
| Git and GitHub | Version control and project hosting |

## Technical Architecture

The application follows a modular architecture in which
each component has a specific responsibility.

### 1. Embedding Generation

Module: `embeddings.py`

Uses Sentence Transformers with the pretrained
all-MiniLM-L6-v2 model to convert text into
384-dimensional numerical embeddings.

Responsibilities:

- Load the pretrained embedding model.
- Prefer the project-local model directory when available.
- Fall back to Hugging Face model caching or downloading.
- Generate embeddings for individual text inputs.
- Generate embeddings for multiple documents.

### 2. Vector Storage

Module: `storage.py`

Implements local persistence for document records
and their corresponding embedding vectors.

Storage design:

- JSON stores document IDs, text, and metadata.
- NumPy NPZ stores numerical embedding vectors.

Responsibilities:

- Save document records and vectors.
- Load previously stored documents and vectors.
- Validate document and embedding counts.
- Maintain persistent indexes across application restarts.

### 3. Similarity Calculation

Module: `similarity.py`

Implements cosine similarity using NumPy.

Responsibilities:

- Calculate the similarity between a query vector
  and multiple document vectors.
- Use vectorized operations for efficient calculations.
- Validate vector dimensions and input values.
- Handle zero vectors and empty document collections.

### 4. Search Engine Integration

Module: `engine.py`

Provides the main SemanticSearchEngine interface
and coordinates the other components.

Responsibilities:

- Initialize the embedding model and vector store.
- Load an existing index automatically.
- Index document collections.
- Generate query embeddings.
- Calculate cosine similarity scores.
- Rank documents by similarity.
- Return the highest-scoring Top-K results.

The current indexing implementation replaces the
existing document index rather than appending to it.

### 5. Package Interface

Module: `__init__.py`

Exposes SemanticSearchEngine as the primary public
interface of the package.

Example:

```python
from semantic_search import SemanticSearchEngine
```

## Public API

### Initialize the engine

```python
engine = SemanticSearchEngine()
```

### Index documents

```python
engine.index_documents(documents)
```

Each document contains:

- `id`: Unique document identifier.
- `text`: Document content.
- `metadata`: Additional document information.

### Search documents

```python
results = engine.search(
    "Python backend development",
    top_k=3,
)
```

Each search result includes:

- Document ID.
- Original document text.
- Document metadata.
- Cosine similarity score.

## Project Structure

```text
ai-04-semantic-search-engine/
│
├── docs/
│   ├── plan.md
│   └── project-summary.md
│
├── models/
│   └── all-MiniLM-L6-v2/
│
├── data/
│   ├── documents.json
│   └── index/
│
├── src/
│   └── semantic_search/
│       ├── __init__.py
│       ├── embeddings.py
│       ├── storage.py
│       ├── similarity.py
│       └── engine.py
│
├── tests/
│   ├── test_embeddings.py
│   ├── test_similarity.py
│   ├── test_storage.py
│   └── test_engine.py
│
├── .gitignore
├── pyproject.toml
└── README.md
```

Note: Downloaded model files and generated index files
are local runtime assets and are excluded from Git.

## Testing and Quality Assurance

The project uses Pytest for automated testing.

Test coverage includes:

- Embedding generation and dimensions.
- Batch embedding generation.
- Invalid and empty input validation.
- Vector storage and loading.
- Cosine similarity calculations.
- Similarity edge cases.
- Document indexing.
- Search ranking and Top-K limits.
- Index persistence across engine restarts.
- Input validation and error handling.

### Test Results

- Total automated tests: 32
- Passing tests: 32
- Failed tests: 0

Ruff is used for Python linting and formatting.

## Learning Outcomes

This project demonstrates practical understanding of:

- Text embeddings and vector representations.
- Pretrained transformer model integration.
- Hugging Face model management and caching.
- Vector storage and persistence.
- Cosine similarity mathematics.
- NumPy vectorized operations.
- Semantic information retrieval.
- Top-K ranking and document retrieval.
- Python modular architecture.
- Dependency injection and test doubles.
- Unit testing and code quality practices.
- Git-based project development.

## Current Limitations

- Local file-based vector storage.
- Exact similarity search across all indexed documents.
- Indexing replaces the existing document collection.
- No incremental indexing or document deletion API.
- No metadata-based filtering.
- No document chunking or file ingestion pipeline.
- No approximate nearest-neighbor indexing.
- No REST API or web interface.
- No RAG or LLM integration.

## Future Improvements

- Incremental document indexing.
- Document update and deletion operations.
- Metadata filtering.
- PDF and other document format ingestion.
- Document chunking and preprocessing.
- FAISS or ChromaDB integration.
- Approximate nearest-neighbor search.
- FastAPI-based REST API.
- Retrieval-Augmented Generation (RAG) integration.

## Final Outcome

Successfully implemented a reusable Python-based
semantic search engine capable of converting text
documents into vector embeddings, persisting those
vectors locally, and retrieving semantically relevant
documents through cosine similarity.

The project establishes the fundamental retrieval
layer that can later be extended into a larger
Retrieval-Augmented Generation (RAG) system.
