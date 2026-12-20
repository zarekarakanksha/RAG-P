
<div align="center">

# RAG-P
### Document-Based Retrieval-Augmented Generation with Semantic Caching

<img src="https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
<img src="https://img.shields.io/badge/Groq-LLM-orange?style=for-the-badge" />
<img src="https://img.shields.io/badge/Valkey-Storage%20%26%20Caching-7B2D8E?style=for-the-badge" />
<img src="https://img.shields.io/badge/Sentence%20Transformers-Embeddings-yellow?style=for-the-badge" />

**A RAG application featuring semantic caching, similarity-based document retrieval, and TTL-based cache management to reduce redundant LLM calls and improve response efficiency.**

</div>

---

## Overview

RAG-P is a document question-answering application that combines Retrieval-Augmented Generation (RAG) with **semantic caching**.

Users can upload PDF documents and ask questions based on their content. The system extracts text, generates embeddings, and stores document chunks in Valkey.

Its key feature is semantic caching: instead of generating a new LLM response for every query, the application checks whether a semantically similar query has already been answered. If a sufficiently similar cached response exists, it is reused; otherwise, relevant document chunks are retrieved and Groq generates a new response.

Valkey also manages document storage, conversation history, rate limiting, and TTL-based expiration.

## Key Features

| Feature | Description |
|---|---|
| Semantic Caching | Reuses responses for semantically similar queries to avoid redundant LLM calls |
| PDF Ingestion | Extracts text and splits documents into manageable chunks |
| Embedding Generation | Generates document and query embeddings using Sentence Transformers |
| Valkey Storage | Stores document chunks and their embeddings |
| Similarity-Based Retrieval | Retrieves relevant document chunks using cosine similarity |
| LLM Response Generation | Generates contextual answers using Groq |
| TTL Management | Automatically expires cached responses, session memory, and rate-limit counters |
| Session Memory | Maintains conversation history using session IDs |
| Rate Limiting | Controls request frequency using time-based counters |
| Corpus Versioning | Separates cached responses across document collection updates |

## Architecture

```text
                  PDF Upload
                      |
                      v
               Text Extraction
                      |
                      v
                   Chunking
                      |
                      v
             Embedding Generation
                      |
                      v
               Valkey Storage
                      |
                      |
User Query -----------+
     |
     v
Query Embedding
     |
     v
Semantic Cache Lookup
     |
     +------ Cache Hit ------> Cached Response
     |                              |
     |                              v
     |                         Session Memory
     |
     +------ Cache Miss
                  |
                  v
           Document Retrieval
                  |
                  v
           Cosine Similarity
                  |
                  v
           Top-k Relevant Chunks
                  |
                  v
               Groq LLM
                  |
                  v
           Generated Response
                  |
                  v
          Cache & Session Storage
```

## Semantic Caching & TTL Management

Valkey powers the semantic caching layer, helping reduce unnecessary LLM calls and repeated response generation.

- **Embedding-Based Matching:** Compares query embeddings with previously cached query embeddings using cosine similarity.
- **Cache Reuse:** Returns an existing response when a sufficiently similar cached query is found.
- **TTL Expiration:** Automatically expires cached entries after a configurable duration.
- **Cache Refresh:** Refreshes the TTL when an existing cached response is reused.
- **Corpus Versioning:** Keeps cached responses associated with the current document collection version.

Valkey also manages session memory and rate-limiting counters using TTL-based expiration.

## Valkey Storage Layer

Valkey acts as the in-memory data store for the application.

| Component | Purpose |
|---|---|
| Document Chunks | Stores extracted PDF text |
| Embeddings | Stores vector representations of document chunks |
| Semantic Cache | Stores query embeddings and generated responses |
| Session Memory | Stores conversation messages by session ID |
| Rate Limiting | Tracks request counts with automatic expiration |
| Corpus Version | Tracks document collection updates |

Document embeddings are currently retrieved and compared using cosine similarity in Python rather than a native Valkey vector-search index.

## Tech Stack

### Backend
<img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" />
<img src="https://img.shields.io/badge/Uvicorn-4051B5?style=flat-square" />

### AI / ML
<img src="https://img.shields.io/badge/Groq-LLM-orange?style=flat-square" />
<img src="https://img.shields.io/badge/Sentence%20Transformers-Embeddings-yellow?style=flat-square" />
<img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" />

### Database & Caching
<img src="https://img.shields.io/badge/Valkey-7B2D8E?style=flat-square" />
<img src="https://img.shields.io/badge/Redis%20Protocol-Compatible-red?style=flat-square&logo=redis&logoColor=white" />

### Tools
<img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" />
<img src="https://img.shields.io/badge/Git-F05032?style=flat-square&logo=git&logoColor=white" />
<img src="https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white" />

## Project Structure

```text
RAG-P/
│
├── rag/
│   ├── main.py
│   ├── pipeline.py
│   └── config.py
│
├── .env.example
├── .gitignore
├── docker-compose.yml
├── pyproject.toml
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/zarekarakanksha/RAG-P.git
cd RAG-P
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Install Dependencies

```bash
pip install -e .
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
REDIS_URL=redis://localhost:6379
```

### 5. Start Valkey

```bash
docker compose up -d
```

### 6. Run the Application

```bash
uvicorn rag.main:app --reload
```

Access the interactive API documentation:

http://127.0.0.1:8000/docs

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Checks application health |
| `/ingest` | POST | Uploads and processes PDF documents |
| `/query` | POST | Asks questions about uploaded documents |
| `/stats` | GET | Retrieves application statistics |

## Future Improvements

- Native Valkey vector search and indexing.
- BetterDB integration for observability and monitoring.
- Improved retrieval and ranking strategies.
- Production deployment and performance optimization.

## Acknowledgements

Inspired by RAG implementation tutorials and learning resources from **Krish Naik Academy × BetterDB**.

This project was developed as a hands-on implementation to explore Retrieval-Augmented Generation, semantic caching, vector embeddings, in-memory data storage, and LLM-powered applications.
