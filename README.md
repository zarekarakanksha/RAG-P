 <div align="center">

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
<img src="https://img.shields.io/badge/Groq-F55036?style=for-the-badge&logo=groq&logoColor=white" />
<img src="https://img.shields.io/badge/Redis-DC382D?style=for-the-badge&logo=redis&logoColor=white" />
<img src="https://img.shields.io/badge/Valkey-6B4FBB?style=for-the-badge&logo=redis&logoColor=white" />
<img src="https://img.shields.io/badge/Sentence_Transformers-FFB000?style=for-the-badge&logo=huggingface&logoColor=black" />

# RAG-P

### *Document-Based Retrieval-Augmented Generation Pipeline*

**Upload. Retrieve. Understand. Generate.**

A PDF-based question-answering application powered by semantic retrieval and LLM integration.

</div>

---

## The Problem

Traditional LLM applications can generate answers without referencing the user's actual documents.

This creates challenges when users need accurate, document-specific information.

**RAG-P addresses this by combining document retrieval with LLM-generated responses.**

Instead of sending questions directly to an LLM, the application:

- Extracts text from uploaded PDF documents.
- Splits documents into smaller chunks.
- Generates semantic embeddings.
- Retrieves relevant chunks based on query similarity.
- Uses the retrieved context to generate answers through Groq.

---

## What's in This Repository

A document-based **Retrieval-Augmented Generation application** built using FastAPI, Redis/Valkey, Sentence Transformers and Groq.

```text
RAG-P/
│
├── rag/
│   ├── config.py       ← Application settings and service clients
│   ├── pipeline.py     ← PDF ingestion, retrieval, caching and memory
│   └── main.py         ← FastAPI endpoints
│
├── .env.example        ← Environment variable template
├── .gitignore
├── docker-compose.yml  ← Local Redis-compatible service configuration
├── pyproject.toml      ← Python project dependencies
└── README.md
```

---

## Architecture

```text
             PDF Upload
                  |
                  v
          FastAPI Application
                  |
                  v
          PDF Text Extraction
                  |
                  v
            Text Chunking
                  |
                  v
       Sentence Transformer
          (Embeddings)
                  |
                  v
           Redis / Valkey
          Document Storage


           User Question
                  |
                  v
           Query Embedding
                  |
                  v
         Semantic Cache Lookup
                  |
             Cache Miss
                  |
                  v
          Similarity Retrieval
                  |
                  v
         Relevant Document Chunks
                  |
                  v
              Groq LLM
                  |
                  v
           Generated Answer
```

---

## Key Features

| Feature | Description |
|---|---|
| PDF Ingestion | Extracts and processes uploaded PDF documents |
| Text Chunking | Splits documents into manageable text segments |
| Embeddings | Converts text into numerical vector representations |
| Semantic Retrieval | Finds relevant document chunks using similarity |
| LLM Integration | Generates contextual answers using Groq |
| Semantic Caching | Caches query responses in Redis |
| Session Memory | Maintains conversational context |
| Rate Limiting | Controls API request frequency |
| REST API | Exposes functionality through FastAPI |

---

## Tech Stack

<div align="center">

### Backend

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />

### AI & Machine Learning

<img src="https://img.shields.io/badge/Groq-F55036?style=for-the-badge&logo=groq&logoColor=white" />
<img src="https://img.shields.io/badge/Sentence_Transformers-FFB000?style=for-the-badge&logo=huggingface&logoColor=black" />
<img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />

### Database & Caching

<img src="https://img.shields.io/badge/Redis-DC382D?style=for-the-badge&logo=redis&logoColor=white" />
<img src="https://img.shields.io/badge/Valkey-6B4FBB?style=for-the-badge&logo=redis&logoColor=white" />

### API & Development Tools

<img src="https://img.shields.io/badge/Swagger-85EA2D?style=for-the-badge&logo=swagger&logoColor=black" />
<img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" />

</div>

| Component | Technology |
|---|---|
| Backend | FastAPI |
| LLM Provider | Groq API |
| Language Model | Llama 3.3 70B Versatile |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Similarity | NumPy |
| PDF Extraction | PyPDF |
| Storage & Caching | Redis / Valkey |
| API Documentation | Swagger UI |

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/zarekarakanksha/RAG-P.git
cd RAG-P
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -e .
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example`.

```env
GROQ_API_KEY=your_groq_api_key
REDIS_URL=redis://localhost:6379
```

### 5. Start Redis / Valkey

Ensure a Redis-compatible service is running locally on port 6379.

If using Docker Compose, verify the configuration and start the service:

```bash
docker compose up -d
```

### 6. Start FastAPI

```bash
python -m uvicorn rag.main:app --reload
```

### 7. Open Swagger UI

```text
http://127.0.0.1:8000/docs
```

Upload a PDF and start asking questions about its contents.

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/ingest` | POST | Upload and process PDF documents |
| `/query` | POST | Ask questions about uploaded documents |
| `/health` | GET | Check application health |
| `/stats` | GET | View application statistics |

---

## Learning Outcomes

- Understanding Retrieval-Augmented Generation architecture.
- Implementing PDF ingestion and text chunking.
- Generating embeddings using Sentence Transformers.
- Performing semantic similarity-based retrieval.
- Integrating LLM APIs into backend applications.
- Implementing Redis-based caching and session storage.
- Building REST APIs using FastAPI.
- Exploring infrastructure considerations for AI applications.

---

## Future Improvements

- BetterDB integration for Redis observability and performance monitoring.
- Improved retrieval accuracy and relevance filtering.
- Document-level metadata filtering.
- Evaluation of retrieval quality and generated responses.
- Enhanced monitoring and performance optimization.

---

## Credits & Inspiration

This project was inspired by the RAG infrastructure and observability concepts demonstrated in the **Krish Naik Academy × BetterDB** tutorial.

The tutorial provided inspiration for exploring Redis infrastructure in RAG applications, semantic caching, session memory, rate limiting and observability.

This repository contains my implementation and modifications as a learning project. BetterDB observability integration is planned as a future enhancement.

---

<div align="center">

**Developed by Akanksha Zarekar**

[GitHub](https://github.com/zarekarakanksha)

</div>
