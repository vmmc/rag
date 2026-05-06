# RAG System (FastAPI + ChromaDB + Hybrid Search)

This project is an end-to-end Retrieval-Augmented Generation (RAG) system built with a focus on simplicity, extensibility, and production-minded design. It’s intentionally not over-engineered, but structured in a way that can evolve into a production-grade system.


It includes:

- A FastAPI backend for ingestion and querying
- A hybrid retrieval system (vector search + BM25)
- A lightweight Streamlit UI for interaction
- Modular components for embeddings, retrieval, and reasoning


## Overview

The system allows you to:
- Ingest raw text
- Chunk and embed it
- Store it in a persistent vector database
- Retrieve relevant context using hybrid search
- Generate answers grounded in retrieved data


## Features

### Retrieval
- Dense vector search using ChromaDB
- Sparse keyword search using BM25
- Score fusion (weighted combination)
- Lightweight reranking layer

### Storage
- Persistent embeddings (no recomputation on restart)
- Local vector store (./data/vector_store)

### API
- /ingest → add new knowledge
- /chat → query the system
- /health → service status

### UI
- Built with Streamlit
- Chat history
- Manual ingestion interface



## Getting Started

1. Install dependencies
pip install -r requirements.txt

2. Set environment variables
Create a .env file:
GEMINI_API_KEY=your_api_key_here

3. Run backend
uvicorn backend.app.api.main:app --reload

4. Run frontend
streamlit run frontend/app.py

## API Usage
Ingest data
curl -X POST "http://127.0.0.1:8000/ingest" \-H "Content-Type: application/json" \-d '{"text": "Your text here"}'

Query the system
curl -X POST "http://127.0.0.1:8000/chat" \-H "Content-Type: application/json" \-d '{"query": "What is FastAPI used for?"}'


## Limitations

- BM25 index rebuilds on ingestion (not optimized for large scale)
- No caching layer
- No async LLM calls
- No evaluation pipeline yet
- No authentication or rate limiting



## Next Improvements

### Retrieval
- Add cross-encoder reranker
- Replace naive BM25 with Elasticsearch/OpenSearch

### Evaluation
- Add Recall@k and F1 metrics
- Build evaluation dataset

### System Design
- Add caching
- Introduce background ingestion jobs
- Make services stateless

### LLM Layer
- Structured outputs (JSON schema)
- Prompt versioning system

### Observability
- Logging + tracing
- Latency tracking
- Retrieval debugging tools

