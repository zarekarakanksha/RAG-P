
from __future__ import annotations

import redis as redis_lib
from groq import AsyncGroq
from sentence_transformers import SentenceTransformer
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore"
    )

    groq_api_key: SecretStr

    redis_url: str = "redis://localhost:6379"
    groq_model: str = "qwen/qwen3.8-27b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    chunk_size: int = 500
    chunk_overlap: int = 50
    cache_threshold: float = 0.85
    cache_ttl_seconds: int = 604800
    session_ttl_seconds: int = 86400
    rate_limit_minute: int = 10
    rate_limit_hour: int = 100


_settings: Settings | None = None
_redis: redis_lib.Redis | None = None
_groq: AsyncGroq | None = None
_embedding_model: SentenceTransformer | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def get_redis() -> redis_lib.Redis:
    global _redis
    if _redis is None:
        _redis = redis_lib.from_url(
            get_settings().redis_url,
            decode_responses=True
        )
    return _redis


def get_groq() -> AsyncGroq:
    global _groq
    if _groq is None:
        _groq = AsyncGroq(
            api_key=get_settings().groq_api_key.get_secret_value()
        )
    return _groq


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(
            get_settings().embedding_model
        )
    return _embedding_model
