from industrial_rag_assistant.rag.schemas import DocumentChunk


def split_text(
    text: str,
    source: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    normalize_whitespace: bool = True,
) -> list[DocumentChunk]:
    """Split text into overlapping chunks for retrieval."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    if normalize_whitespace:
        normalized_text = " ".join(text.split())
    else:
        normalized_text = text

    if not normalized_text:
        return []

    chunks: list[DocumentChunk] = []
    start = 0
    chunk_index = 0

    while start < len(normalized_text):
        end = start + chunk_size
        if end < len(normalized_text):
            last_space_index = normalized_text.rfind(" ", start, end)
            if last_space_index > start:
                end = last_space_index

        chunk_text = normalized_text[start:end]

        chunks.append(
            DocumentChunk(
                text=chunk_text,
                source=source,
                chunk_index=chunk_index,
            )
        )

        if end >= len(normalized_text):
            break

        next_start = max(0, end - chunk_overlap)

        if next_start > 0:
            next_space_index = normalized_text.rfind(" ", 0, next_start)
            if next_space_index != -1:
                next_start = next_space_index + 1

        if next_start <= start:
            next_start = end
        start = next_start
        chunk_index += 1

    return chunks
