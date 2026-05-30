from fastapi import FastAPI
from pathlib import Path

from industrial_rag_assistant.rag.ingestion import ingest_text_file, ingest_document
from industrial_rag_assistant.api.schemas import (
    HealthResponse,
    RootResponse,
    VersionResponse,
    ChunkResponse,
    SearchRequest,
    AskRequest,
    AskResponse,
    ScoredChunkResponse,
    IngestResponse,
    DocumentIngestRequest,
    SourceResponse,
)
from industrial_rag_assistant.core.settings import settings
from industrial_rag_assistant.rag.retrieval import (
    search_chunks_by_keywords,
    search_chunks_by_embeddings,
    search_chunks_by_embeddings_with_scores,
)
from industrial_rag_assistant.rag.answering import build_draft_answer
from industrial_rag_assistant.rag.schemas import DocumentChunk
from industrial_rag_assistant.rag.vector_store import (
    search_similar_chunks,
    upsert_chunks,
)
from industrial_rag_assistant.rag.llm import generate_ollama_answer

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
)


def get_demo_chunks() -> list[DocumentChunk]:
    file_path = Path("data/raw/safety_demo.txt")

    return ingest_text_file(file_path=file_path, chunk_size=250, chunk_overlap=50)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check() -> dict[str, str]:
    """Return a simple status response for local smoke checks."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "environment": settings.app_env,
    }


@app.get("/", response_model=RootResponse, tags=["system"])
def root() -> dict[str, str]:
    return {
        "message": "Industrial RAG Assistant API",
        "docs": "/docs",
    }


@app.get("/version", response_model=VersionResponse, tags=["system"])
def version() -> dict[str, str]:
    return {
        "version": "0.1.0",
        "stage": "mvp",
    }


@app.get("/demo/chunks", response_model=list[ChunkResponse], tags=["demo"])
def demo_chunks() -> list[ChunkResponse]:
    chunks = get_demo_chunks()

    return [
        ChunkResponse(
            text=chunk.text, source=chunk.source, chunk_index=chunk.chunk_index
        )
        for chunk in chunks
    ]


@app.post("/demo/search", response_model=list[ChunkResponse], tags=["demo"])
def demo_search(request: SearchRequest) -> list[ChunkResponse]:
    chunks = get_demo_chunks()

    results = search_chunks_by_keywords(
        query=request.query, chunks=chunks, limit=request.limit
    )

    return [
        ChunkResponse(
            text=chunk.text, source=chunk.source, chunk_index=chunk.chunk_index
        )
        for chunk in results
    ]


@app.post("/demo/ask", response_model=AskResponse, tags=["demo"])
def demo_ask(request: AskRequest) -> AskResponse:
    chunks = get_demo_chunks()

    results = search_chunks_by_keywords(
        query=request.query, chunks=chunks, limit=request.limit
    )

    answer = build_draft_answer(query=request.query, chunks=results)

    sources = [
        ChunkResponse(
            text=chunk.text, source=chunk.source, chunk_index=chunk.chunk_index
        )
        for chunk in results
    ]

    return AskResponse(answer=answer, sources=sources)


@app.post("/demo/semantic-search", response_model=list[ChunkResponse], tags=["demo"])
def demo_semantic_search(request: SearchRequest) -> list[ChunkResponse]:
    chunks = get_demo_chunks()

    results = search_chunks_by_embeddings(
        query=request.query,
        chunks=chunks,
        limit=request.limit,
    )

    return [
        ChunkResponse(
            text=chunk.text, source=chunk.source, chunk_index=chunk.chunk_index
        )
        for chunk in results
    ]


@app.post("/demo/semantic-ask", response_model=AskResponse, tags=["demo"])
def demo_semantic_ask(request: AskRequest) -> AskResponse:
    chunks = get_demo_chunks()

    results = search_chunks_by_embeddings(
        query=request.query,
        chunks=chunks,
        limit=request.limit,
    )

    answer = build_draft_answer(query=request.query, chunks=results)

    sources = [
        ChunkResponse(
            text=chunk.text, source=chunk.source, chunk_index=chunk.chunk_index
        )
        for chunk in results
    ]

    return AskResponse(answer=answer, sources=sources)


@app.post(
    "/demo/semantic-search-with-scores",
    response_model=list[ScoredChunkResponse],
    tags=["demo"],
)
def demo_semantic_search_with_scores(
    request: SearchRequest,
) -> list[ScoredChunkResponse]:
    chunks = get_demo_chunks()

    results = search_chunks_by_embeddings_with_scores(
        query=request.query,
        chunks=chunks,
        limit=request.limit,
        score_threshold=request.score_threshold,
    )

    return [
        ScoredChunkResponse(
            text=result.chunk.text,
            source=result.chunk.source,
            chunk_index=result.chunk.chunk_index,
            score=result.score,
        )
        for result in results
    ]


@app.post(
    "/demo/qdrant-search", response_model=list[ScoredChunkResponse], tags=["demo"]
)
def demo_qdrant_search(request: SearchRequest) -> list[ScoredChunkResponse]:
    results = search_similar_chunks(
        query=request.query,
        limit=request.limit,
        score_threshold=request.score_threshold,
        keyword_boost=request.keyword_boost,
    )

    return [
        ScoredChunkResponse(
            text=result.chunk.text,
            source=result.chunk.source,
            chunk_index=result.chunk.chunk_index,
            score=result.score,
        )
        for result in results
    ]


@app.post("/demo/qdrant-ask", response_model=AskResponse, tags=["demo"])
def demo_qdrant_ask(request: AskRequest) -> AskResponse:
    results = search_similar_chunks(
        query=request.query,
        limit=request.limit,
        score_threshold=request.score_threshold,
        keyword_boost=request.keyword_boost,
    )

    chunks = [result.chunk for result in results]

    answer = build_draft_answer(
        query=request.query,
        chunks=chunks,
    )

    sources = [
        SourceResponse(
            text=result.chunk.text,
            source=result.chunk.source,
            chunk_index=result.chunk.chunk_index,
            score=result.score,
        )
        for result in results
    ]

    return AskResponse(
        answer=answer,
        sources=sources,
    )


@app.post("/demo/ingest", response_model=IngestResponse, tags=["demo"])
def demo_ingest() -> IngestResponse:
    chunks = get_demo_chunks()
    upsert_chunks(chunks)

    return IngestResponse(
        indexed_chunks=len(chunks),
        collection=settings.qdrant_collection,
    )


@app.post("/demo/ollama-ask", response_model=AskResponse, tags=["demo"])
def demo_ollama_ask(request: AskRequest) -> AskResponse:
    results = search_similar_chunks(
        query=request.query,
        limit=request.limit,
        score_threshold=request.score_threshold,
        keyword_boost=request.keyword_boost,
    )

    chunks = [result.chunk for result in results]

    answer = generate_ollama_answer(
        query=request.query,
        chunks=chunks,
    )

    sources = [
        SourceResponse(
            text=result.chunk.text,
            source=result.chunk.source,
            chunk_index=result.chunk.chunk_index,
            score=result.score,
        )
        for result in results
    ]

    return AskResponse(
        answer=answer,
        sources=sources,
    )


@app.post("/documents/ingest", response_model=IngestResponse, tags=["documents"])
def ingest_document_endpoint(request: DocumentIngestRequest) -> IngestResponse:
    chunks = ingest_document(
        file_path=Path(request.file_path),
        chunk_size=request.chunk_size,
        chunk_overlap=request.chunk_overlap,
    )

    upsert_chunks(chunks)

    return IngestResponse(
        indexed_chunks=len(chunks),
        collection=settings.qdrant_collection,
    )


@app.post("/ask", response_model=AskResponse, tags=["assistant"])
def ask(request: AskRequest) -> AskResponse:
    results = search_similar_chunks(
        query=request.query,
        limit=request.limit,
        score_threshold=request.score_threshold,
        keyword_boost=request.keyword_boost,
    )

    chunks = [result.chunk for result in results]

    answer = generate_ollama_answer(
        query=request.query,
        chunks=chunks,
    )

    sources = [
        SourceResponse(
            text=result.chunk.text,
            source=result.chunk.source,
            chunk_index=result.chunk.chunk_index,
            score=result.score,
        )
        for result in results
    ]

    return AskResponse(
        answer=answer,
        sources=sources,
    )
