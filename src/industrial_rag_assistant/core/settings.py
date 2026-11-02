import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "Industrial RAG Assistant")
    app_env: str = os.getenv("APP_ENV", "local")
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "industrial_corpus_bge_m3_v2")
    postgres_dsn: str = os.getenv(
        "POSTGRES_DSN",
        "postgresql://rag_user:rag_password@localhost:5432/rag_db",
    )
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen3.5:9b-q4_K_M")


settings = Settings()
