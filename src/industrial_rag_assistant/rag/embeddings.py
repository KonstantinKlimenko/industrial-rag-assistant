from functools import lru_cache
import os

from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-m3"


@lru_cache(maxsize=1)
def get_embeddings_model() -> SentenceTransformer:
    return SentenceTransformer(os.getenv("EMBEDDING_MODEL_PATH") or MODEL_NAME)


def embed_text(text: str) -> list[float]:
    model = get_embeddings_model()
    embedding = model.encode(text)

    return embedding.tolist()
