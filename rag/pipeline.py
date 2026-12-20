
from __future__ import annotations

import hashlib
import io
import json
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pypdf
from fastapi import HTTPException

from .config import (
    get_embedding_model,
    get_groq,
    get_redis,
    get_settings,
)


# Minimum cosine similarity for a retrieved document chunk.
# We can tune this after testing with your PDFs.
MIN_RETRIEVAL_SIMILARITY = 0.25


# ── Redis key helpers ────────────────────────────────────────────────


def _safe_id(value: str) -> str:
    """Hash IDs so arbitrary user/session values cannot alter Redis keys."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def user_doc_pattern(user_id: str) -> str:
    return f"rag:doc:{_safe_id(user_id)}:*"


def corpus_version_key(user_id: str) -> str:
    return f"rag:user:{_safe_id(user_id)}:corpus_version"


def cache_prefix(user_id: str, version: int) -> str:
    return f"semantic_cache:{_safe_id(user_id)}:{version}:"


def cache_key(query: str, user_id: str, version: int) -> str:
    query_hash = hashlib.sha256(query.strip().lower().encode()).hexdigest()
    return f"{cache_prefix(user_id, version)}{query_hash}"


def rate_key(user_id: str, window: str) -> str:
    return f"rate_limit:{_safe_id(user_id)}:{window}"


def session_key(session_id: str, user_id: str) -> str:
    return (
        f"langchain:memory:session:"
        f"{_safe_id(user_id)}:{_safe_id(session_id)}"
    )


# ── General helpers ──────────────────────────────────────────────────


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)

    if va.shape != vb.shape:
        return 0.0

    denominator = np.linalg.norm(va) * np.linalg.norm(vb)

    if denominator == 0:
        return 0.0

    return float(np.dot(va, vb) / denominator)


def _chunk_text(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Invalid chunk size or overlap")

    chunks = []
    start = 0
    step = size - overlap

    while start < len(text):
        chunk = text[start:start + size].strip()

        if len(chunk) > 20:
            chunks.append(chunk)

        start += step

    return chunks


def _embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate normalized embeddings locally."""
    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return embeddings.tolist()


def _embed_query(query: str) -> list[float]:
    """Generate one normalized query embedding."""
    model = get_embedding_model()

    embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return embedding.tolist()


def _get_corpus_version(user_id: str) -> int:
    """Return the current document collection version for this user."""
    r = get_redis()
    value = r.get(corpus_version_key(user_id))
    return int(value) if value else 0


# ── Rate limiting ────────────────────────────────────────────────────


def check_rate_limit(user_id: str) -> None:
    s = get_settings()
    r = get_redis()

    minute_key = rate_key(user_id, "minute")
    hour_key = rate_key(user_id, "hour")

    minute_count = r.incr(minute_key)

    if minute_count == 1:
        r.expire(minute_key, 60)

    hour_count = r.incr(hour_key)

    if hour_count == 1:
        r.expire(hour_key, 3600)

    if minute_count > s.rate_limit_minute:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Rate limit exceeded: "
                f"{minute_count}/{s.rate_limit_minute} per minute"
            ),
        )

    if hour_count > s.rate_limit_hour:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Rate limit exceeded: "
                f"{hour_count}/{s.rate_limit_hour} per hour"
            ),
        )


# ── PDF ingestion ────────────────────────────────────────────────────


async def ingest_pdf(
    file_bytes: bytes,
    filename: str,
    user_id: str,
) -> dict:
    """
    Extract PDF text, split it into chunks, generate embeddings,
    and store the chunks under a user-specific Redis namespace.
    """
    s = get_settings()
    r = get_redis()

    reader = pypdf.PdfReader(io.BytesIO(file_bytes))

    full_text = "\n".join(
        page.extract_text() or ""
        for page in reader.pages
    )

    if not full_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Could not extract text from PDF",
        )

    chunks = _chunk_text(
        full_text,
        s.chunk_size,
        s.chunk_overlap,
    )

    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="PDF does not contain enough extractable text",
        )

    # Generate a unique ID for this uploaded PDF.
    document_id = str(uuid.uuid4())

    # Generate embeddings in batches.
    all_embeddings = []
    batch_size = 32

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        all_embeddings.extend(_embed_texts(batch))

    # Store chunks under this user's namespace.
    user_hash = _safe_id(user_id)
    pipe = r.pipeline(transaction=False)
    keys_written = []

    for idx, (chunk, embedding) in enumerate(
        zip(chunks, all_embeddings)
    ):
        key = (
            f"rag:doc:{user_hash}:"
            f"{document_id}:{idx}"
        )

        pipe.hset(
            key,
            mapping={
                "content": chunk,
                "embedding": json.dumps(embedding),
                "source": filename,
                "document_id": document_id,
                "user_id": user_hash,
                "chunk_idx": str(idx),
                "chunk_size": str(len(chunk)),
            },
        )

        keys_written.append(key)

    pipe.execute()

    # Increment the corpus version after storing the new PDF.
    # This prevents old cached answers from being reused.
    new_version = r.incr(corpus_version_key(user_id))

    return {
        "message": "PDF ingested successfully",
        "source": filename,
        "document_id": document_id,
        "chunks_stored": len(chunks),
        "corpus_version": new_version,
        "keys_preview": keys_written[:3],
    }


# ── Semantic cache ───────────────────────────────────────────────────


def _cached_response(
    entry: dict,
    query_embedding: list[float],
) -> tuple[float, str | None]:

    if not entry.get("embedding") or not entry.get("response"):
        return 0.0, None

    try:
        cached_embedding = json.loads(entry["embedding"])

        similarity = cosine_similarity(
            query_embedding,
            cached_embedding,
        )

        return similarity, entry["response"]

    except (ValueError, TypeError, json.JSONDecodeError):
        return 0.0, None


async def semantic_cache_lookup(
    query: str,
    query_embedding: list[float],
    user_id: str,
    version: int,
) -> str | None:
    """
    Check the exact query first, then search semantically similar
    cache entries belonging to the same user and corpus version.
    """
    s = get_settings()
    r = get_redis()

    prefix = cache_prefix(user_id, version)
    exact_key = cache_key(query, user_id, version)

    exact_similarity, exact_response = _cached_response(
        r.hgetall(exact_key),
        query_embedding,
    )

    if (
        exact_response
        and exact_similarity >= s.cache_threshold
    ):
        r.expire(exact_key, s.cache_ttl_seconds)
        return exact_response

    best_key = None
    best_similarity = exact_similarity
    best_response = None

    # Search only this user's cache for this corpus version.
    for key in r.scan_iter(match=f"{prefix}*"):

        if key == exact_key or r.type(key) != "hash":
            continue

        similarity, response = _cached_response(
            r.hgetall(key),
            query_embedding,
        )

        if response and similarity > best_similarity:
            best_key = key
            best_similarity = similarity
            best_response = response

    if (
        best_key
        and best_response
        and best_similarity >= s.cache_threshold
    ):
        r.expire(best_key, s.cache_ttl_seconds)
        return best_response

    return None


def store_cache_entry(
    query: str,
    query_embedding: list[float],
    response: str,
    model: str,
    user_id: str,
    version: int,
) -> None:
    """Store a cached answer with a user-specific key and TTL."""
    s = get_settings()
    r = get_redis()

    key = cache_key(query, user_id, version)

    r.hset(
        key,
        mapping={
            "query": query,
            "embedding": json.dumps(query_embedding),
            "response": response,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "corpus_version": str(version),
        },
    )

    r.expire(key, s.cache_ttl_seconds)


# ── Document retrieval ───────────────────────────────────────────────


def retrieve_docs(
    query_embedding: list[float],
    user_id: str,
    top_k: int = 3,
) -> list[dict]:
    """
    Search only the current user's document chunks.
    Rank by cosine similarity and discard weak matches.
    """
    r = get_redis()
    scores = []

    pattern = user_doc_pattern(user_id)

    for key in r.scan_iter(match=pattern):
        entry = r.hgetall(key)

        if not entry.get("embedding"):
            continue

        try:
            document_embedding = json.loads(entry["embedding"])

            similarity = cosine_similarity(
                query_embedding,
                document_embedding,
            )

            if similarity < MIN_RETRIEVAL_SIMILARITY:
                continue

            scores.append({
                "content": entry.get("content", ""),
                "source": entry.get("source", "Unknown"),
                "similarity": similarity,
                "chunk_idx": entry.get("chunk_idx", ""),
                "document_id": entry.get("document_id", ""),
            })

        except (ValueError, TypeError, json.JSONDecodeError):
            continue

    scores.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    return scores[:top_k]


# ── Session memory ───────────────────────────────────────────────────


def store_session_message(
    session_id: str,
    user_id: str,
    role: str,
    content: str,
) -> None:
    """Store a message in a user-specific session."""
    s = get_settings()
    r = get_redis()

    key = session_key(session_id, user_id)
    index = r.hlen(key)

    r.hset(
        key,
        f"msg_{index}",
        json.dumps({
            "role": role,
            "content": content,
        }),
    )

    r.expire(key, s.session_ttl_seconds)


def get_session_history(
    session_id: str,
    user_id: str,
    limit: int = 6,
) -> list[dict]:
    """Read the most recent session messages."""
    r = get_redis()
    key = session_key(session_id, user_id)

    entries = r.hgetall(key)

    messages = []

    for field, value in entries.items():
        try:
            index = int(field.replace("msg_", ""))
            message = json.loads(value)

            if message.get("role") in ("user", "assistant"):
                messages.append((index, message))

        except (ValueError, TypeError, json.JSONDecodeError):
            continue

    messages.sort(key=lambda item: item[0])

    return [
        message
        for _, message in messages[-limit:]
    ]


# ── Full RAG pipeline ─────────────────────────────────────────────────


async def query_rag(
    query: str,
    user_id: str,
    session_id: str,
) -> dict:
    """
    Rate limit → embed → cache lookup → retrieve → Groq response
    → cache store → session memory.
    """
    s = get_settings()
    client = get_groq()

    t0 = time.perf_counter()

    user_id = user_id.strip() or "demo"
    session_id = session_id.strip() or "default"

    # 1. Rate limit.
    check_rate_limit(user_id)

    # 2. Embed the query.
    query_embedding = _embed_query(query)

    # 3. Get the user's current document collection version.
    version = _get_corpus_version(user_id)

    if version == 0:
        raise HTTPException(
            status_code=404,
            detail="No documents ingested for this user. Upload a PDF first.",
        )

    # 4. Check the user's semantic cache.
    cached = await semantic_cache_lookup(
        query,
        query_embedding,
        user_id,
        version,
    )

    if cached:
        store_session_message(
            session_id, user_id, "user", query
        )
        store_session_message(
            session_id, user_id, "assistant", cached
        )

        return {
            "response": cached,
            "cache_hit": True,
            "session_id": session_id,
            "docs_used": 0,
            "corpus_version": version,
            "latency_ms": round(
                (time.perf_counter() - t0) * 1000, 1
            ),
        }

    # 5. Retrieve relevant chunks from this user's PDFs only.
    docs = retrieve_docs(
        query_embedding,
        user_id,
        top_k=3,
    )

    if not docs:
        raise HTTPException(
            status_code=404,
            detail=(
                "No sufficiently relevant document chunks found. "
                "Try a question related to the uploaded PDF."
            ),
        )

    # 6. Build the context.
    context_parts = []

    for doc in docs:
        context_parts.append(
            f"Source: {doc['source']}\n"
            f"Content:\n{doc['content']}"
        )

    context = "\n\n---\n\n".join(context_parts)

    # Retrieve earlier messages for this user's session.
    history = get_session_history(
        session_id,
        user_id,
        limit=6,
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a document question-answering assistant. "
                "Answer using the provided document context. "
                "If the answer is not supported by the context, "
                "clearly say that the uploaded documents do not "
                "provide the information. Do not invent facts. "
                "Be concise."
            ),
        }
    ]

    # Add earlier conversation turns.
    messages.extend(history)

    # Add the current question and retrieved document context.
    messages.append({
        "role": "user",
        "content": (
            f"Document context:\n{context}\n\n"
            f"Current question: {query}"
        ),
    })

    # 7. Generate the answer using Groq.
    completion = await client.chat.completions.create(
        model=s.groq_model,
        messages=messages,
        max_completion_tokens=512,
    )

    response = (
        completion.choices[0].message.content or ""
    )

    # 8. Cache the answer for this user and corpus version.
    store_cache_entry(
        query,
        query_embedding,
        response,
        s.groq_model,
        user_id,
        version,
    )

    # 9. Store the conversation messages.
    store_session_message(
        session_id, user_id, "user", query
    )
    store_session_message(
        session_id, user_id, "assistant", response
    )

    return {
        "response": response,
        "cache_hit": False,
        "session_id": session_id,
        "docs_used": len(docs),
        "sources": list(dict.fromkeys(
            doc["source"] for doc in docs
        )),
        "corpus_version": version,
        "latency_ms": round(
            (time.perf_counter() - t0) * 1000, 1
        ),
    }
