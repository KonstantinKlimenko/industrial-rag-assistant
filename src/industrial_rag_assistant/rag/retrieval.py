from industrial_rag_assistant.rag.schemas import DocumentChunk, ScoredChunk
from industrial_rag_assistant.rag.embeddings import embed_text
from industrial_rag_assistant.rag.vector_math import cosine_similarity
import re


def tokenize(text: str) -> set[str]:
    words = re.findall(r"[а-яa-zё0-9]+", text.lower())
    return {word for word in words if len(word) > 2}


def search_chunks_by_keywords(
    query: str,
    chunks: list[DocumentChunk],
    limit: int = 3,
) -> list[DocumentChunk]:
    query_words = tokenize(query)

    scored_chunks: list[tuple[int, DocumentChunk]] = []

    for chunk in chunks:
        chunk_words = tokenize(chunk.text)
        score = len(query_words & chunk_words)

        if score > 0:
            scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)

    return [chunk for _, chunk in scored_chunks[:limit]]


def search_chunks_by_embeddings(
    query: str,
    chunks: list[DocumentChunk],
    limit: int = 3,
) -> list[DocumentChunk]:
    query_vector = embed_text(query)

    scored_chunks: list[tuple[float, DocumentChunk]] = []

    for chunk in chunks:
        chunk_vector = embed_text(chunk.text)
        score = cosine_similarity(query_vector, chunk_vector)
        scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)

    return [chunk for _, chunk in scored_chunks[:limit]]


def search_chunks_by_embeddings_with_scores(
    query: str,
    chunks: list[DocumentChunk],
    limit: int = 3,
    score_threshold: float | None = None,
) -> list[ScoredChunk]:
    query_vector = embed_text(query)

    scored_chunks: list[ScoredChunk] = []

    for chunk in chunks:
        chunk_vector = embed_text(chunk.text)
        score = cosine_similarity(query_vector, chunk_vector)
        if score_threshold is not None and score < score_threshold:
            continue
        scored_chunks.append(
            ScoredChunk(
                chunk=chunk,
                score=score,
            )
        )

    scored_chunks.sort(key=lambda item: item.score, reverse=True)

    return scored_chunks[:limit]


def keyword_overlap_score(query: str, text: str) -> int:
    query_words = tokenize(query)
    text_words = tokenize(text)

    return len(query_words & text_words)
