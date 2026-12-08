
# AI-04 — Semantic Search Engine

> Search by meaning, not just keywords.

A lightweight Python-based semantic search engine that converts documents into numerical embeddings using Hugging Face Sentence Transformers and retrieves semantically similar content using cosine similarity.

## Overview

Traditional keyword search looks for matching words. Semantic search looks for meaning.

For example, a search for:

`How do I create a backend API using Python?`

Can retrieve documents discussing FastAPI, REST APIs, and Python backend development, even when they don't contain the exact search phrase.

This project demonstrates the fundamentals of semantic retrieval without depending on a dedicated vector database.

## Features

- Generate text embeddings using Sentence Transformers.
- Use the `all-MiniLM-L6-v2` embedding model.
- Generate 384-dimensional document vectors.
- Store document information in JSON.
- Persist embedding vectors using NumPy compressed files.
- Calculate cosine similarity using NumPy.
- Retrieve the most relevant documents using Top-K ranking.
- Automatically load an existing vector index.
- Support project-local model files or Hugging Face model caching.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.14 | Core implementation |
| Sentence Transformers | Embedding generation |
| Hugging Face | Pretrained embedding model |
| NumPy | Vector operations and similarity |
| JSON | Document storage |
| NPZ | Persistent vector storage |
| Pytest | Automated testing |
| Ruff | Linting and formatting |

## Architecture

```text
                 User Query
                     |
                     v
              EmbeddingModel
                     |
                     v
               Query Vector
                     |
                     v
             Cosine Similarity
                     |
          +----------+----------+
          |                     |
          v                     v
    Document Vectors       VectorStore
          |                     |
          +----------+----------+
                     |
                     v
              Similarity Scores
                     |
                     v
                Top-K Ranking
                     |
                     v
              Search Results
```

### Project Structure

```text
ai-04-semantic-search-engine/
├── docs/
├── models/
├── data/
├── src/
│   └── semantic_search/
│       ├── __init__.py
│       ├── embeddings.py
│       ├── storage.py
│       ├── similarity.py
│       └── engine.py
├── tests/
│   ├── test_embeddings.py
│   ├── test_similarity.py
│   ├── test_storage.py
│   └── test_engine.py
├── .gitignore
├── pyproject.toml
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ai-04-semantic-search-engine.git

cd ai-04-semantic-search-engine
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -e ".[dev]"
```

### 4. Load the embedding model

The engine uses:

`sentence-transformers/all-MiniLM-L6-v2`

If the project-local model directory exists, it is preferred. Otherwise, Sentence Transformers loads the model from the Hugging Face cache or downloads it when needed.

To download it into the project-local directory:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='sentence-transformers/all-MiniLM-L6-v2', local_dir='models/all-MiniLM-L6-v2')"
```

The downloaded model files are excluded from Git.

## Usage

```python
from semantic_search import SemanticSearchEngine

documents = [
    {
        "id": "doc-001",
        "text": "Python is a popular programming language.",
        "metadata": {"category": "programming"},
    },
    {
        "id": "doc-002",
        "text": "FastAPI is a modern framework for building REST APIs.",
        "metadata": {"category": "backend"},
    },
    {
        "id": "doc-003",
        "text": "Machine learning uses algorithms to learn from data.",
        "metadata": {"category": "AI"},
    },
]

# Initialize the engine
engine = SemanticSearchEngine()

# Index documents
engine.index_documents(documents)

# Search documents
results = engine.search(
    "How can I build a Python backend API?",
    top_k=3,
)

# Display results
for result in results:
    print(f"ID: {result['id']}")
    print(f"Text: {result['text']}")
    print(f"Score: {result['score']:.4f}")
    print(f"Metadata: {result['metadata']}")
```

## API Reference

### SemanticSearchEngine

```python
engine = SemanticSearchEngine(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    storage_dir="data/index",
)
```

### index_documents(documents)

Generates embeddings for the supplied documents and saves the resulting index.

```python
engine.index_documents(documents)
```

The current implementation replaces the existing index.

### search(query, top_k=5)

Converts the query into an embedding, compares it with stored document vectors, and returns the highest-scoring results.

```python
results = engine.search(
    query="Python backend development",
    top_k=3,
)
```

Each result contains:

- `id`: Document identifier.
- `text`: Original document text.
- `metadata`: Document metadata.
- `score`: Cosine similarity score.

## Running Tests

Run the complete test suite:

```bash
python -m pytest -v
```

Run code-quality checks:

```bash
ruff check .
ruff format --check .
```

## Storage Design

The project uses simple local persistence rather than a dedicated vector database.

| File | Responsibility |
|---|---|
| `documents.json` | Stores document content and metadata |
| `embeddings.npz` | Stores numerical embedding vectors |

This design keeps the implementation lightweight and makes the fundamentals of vector storage easier to understand.

## Current Limitations

- The index is stored locally on disk.
- Indexing replaces the existing collection.
- No incremental document updates or deletion API.
- No approximate nearest-neighbor index.
- No REST API or web interface.
- No RAG or LLM integration.

## Future Improvements

- Incremental document indexing.
- Document update and deletion operations.
- FAISS or ChromaDB integration.
- Approximate nearest-neighbor search.
- REST API using FastAPI.
- Retrieval-Augmented Generation (RAG).

## Learning Outcomes

This project demonstrates:

- Text embedding generation.
- Vector representations.
- Cosine similarity.
- Vector storage and persistence.
- Top-K retrieval and ranking.
- NumPy vectorization.
- Python package organization.
- Unit testing and dependency injection.

## License

This project is licensed under the MIT License.
