
from __future__ import annotations

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .config import get_redis, get_settings
from .pipeline import ingest_pdf, query_rag

app = FastAPI(title="BetterDB RAG Demo", version="1.0.0")


class QueryRequest(BaseModel):
    query: str
    session_id: str = "default"


@app.get("/health")
def health():
    r = get_redis()

    try:
        r.ping()
    except Exception:
        return {"redis": "error"}

    namespaces = [
        "rag:doc:*",
        "semantic_cache:*",
        "rate_limit:*",
        "langchain:memory:session:*",
    ]

    counts = {
        pattern.rstrip("*"): sum(1 for _ in r.scan_iter(pattern))
        for pattern in namespaces
    }

    return {"redis": "ok", "key_counts": counts}


@app.post("/ingest")
async def ingest(
    file: UploadFile = File(...),
    x_user_id: str = Header(default="demo"),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported",
        )

    content = await file.read()

    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="PDF too large (max 20 MB)",
        )

    # Pass user_id to the pipeline so documents can be isolated.
    result = await ingest_pdf(content, file.filename, x_user_id)

    return JSONResponse(content=result, status_code=201)


@app.post("/query")
async def query(
    body: QueryRequest,
    x_user_id: str = Header(default="demo"),
):
    if not body.query.strip():
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty",
        )

    result = await query_rag(
        body.query,
        x_user_id,
        body.session_id,
    )

    return result


@app.get("/stats")
def stats():
    r = get_redis()
    s = get_settings()

    namespaces = {
        "rag:doc": "rag:doc:*",
        "semantic_cache": "semantic_cache:*",
        "rate_limit": "rate_limit:*",
        "langchain:memory:session": "langchain:memory:session:*",
    }

    result = {}

    for ns, pattern in namespaces.items():
        keys = list(r.scan_iter(pattern))
        sample = keys[:3]

        result[ns] = {
            "count": len(keys),
            "sample_keys": sample,
            "sample_ttls": {k: r.ttl(k) for k in sample},
        }

    result["_config"] = {
        "embedding_model": s.embedding_model,
        "llm_model": s.groq_model,
        "cache_threshold": s.cache_threshold,
        "cache_ttl_seconds": s.cache_ttl_seconds,
        "session_ttl_seconds": s.session_ttl_seconds,
        "rate_limit_minute": s.rate_limit_minute,
    }

    return result
