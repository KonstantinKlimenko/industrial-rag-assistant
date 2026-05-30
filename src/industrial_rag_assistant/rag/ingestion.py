from pathlib import Path

from industrial_rag_assistant.rag.chunker import split_text
from industrial_rag_assistant.rag.loaders import load_document
from industrial_rag_assistant.rag.schemas import DocumentChunk


def ingest_text_file(
    file_path: Path,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    return ingest_document(
        file_path=file_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def ingest_document(
    file_path: Path,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    text = load_document(file_path)

    return split_text(
        text=text,
        source=normalize_source_path(file_path),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def normalize_source_path(file_path: Path) -> str:
    return file_path.as_posix()
