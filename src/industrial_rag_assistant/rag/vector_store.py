from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from industrial_rag_assistant.rag.embeddings import embed_text
from industrial_rag_assistant.rag.schemas import DocumentChunk, ScoredChunk
import hashlib

from industrial_rag_assistant.core.settings import settings
from industrial_rag_assistant.rag.retrieval import keyword_overlap_score

VECTOR_SIZE = 1024


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)


def ensure_collection_exists() -> None:
    client = get_qdrant_client()

    collection_names = [
        collection.name for collection in client.get_collections().collections
    ]

    if settings.qdrant_collection in collection_names:
        return

    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )


def build_point_id(chunk: DocumentChunk) -> int:
    raw_id = f"{chunk.source}:{chunk.chunk_index}".encode("utf-8")
    digest = hashlib.sha256(raw_id).hexdigest()

    return int(digest[:16], 16)


def upsert_chunks(chunks: list[DocumentChunk]) -> None:
    ensure_collection_exists()
    client = get_qdrant_client()

    points = []

    for chunk in chunks:
        points.append(
            PointStruct(
                id=build_point_id(chunk),
                vector=embed_text(chunk.text),
                payload={
                    "text": chunk.text,
                    "source": chunk.source,
                    "chunk_index": chunk.chunk_index,
                },
            )
        )

    client.upsert(collection_name=settings.qdrant_collection, points=points)


def search_similar_chunks(
    query: str,
    limit: int = 3,
    score_threshold: float | None = None,
    keyword_boost: float = 0.0,
) -> list[ScoredChunk]:
    ensure_collection_exists()
    client = get_qdrant_client()

    query_vector = embed_text(query)
    candidate_limit = 5 * limit if keyword_boost > 0 else limit

    search_response = client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        limit=candidate_limit,
        score_threshold=None,
    )

    search_results = search_response.points

    scored_chunks: list[ScoredChunk] = []

    for result in search_results:
        payload = result.payload or {}

        chunk = DocumentChunk(
            text=str(payload["text"]),
            source=str(payload["source"]),
            chunk_index=int(payload["chunk_index"]),
        )

        keyword_score = keyword_overlap_score(query=query, text=chunk.text)
        final_score = result.score + keyword_boost * keyword_score

        if score_threshold is not None and final_score < score_threshold:
            continue

        scored_chunks.append(ScoredChunk(chunk=chunk, score=final_score))

    scored_chunks.sort(key=lambda item: item.score, reverse=True)

    return scored_chunks[:limit]
