from industrial_rag_assistant.rag.schemas import DocumentChunk


def build_draft_answer(query: str, chunks: list[DocumentChunk]) -> str:
    if not chunks:
        return "Не удалось найти релевантную информацию в документах."

    context = "\n\n".join(chunk.text for chunk in chunks)

    return f"Черновик ответа на вопрос: {query}\n\n" f"Найденный контекст: \n{context}"


def build_rag_prompt(query: str, chunks: list[DocumentChunk]) -> str:
    if not chunks:
        return (
            "Контекст не найден.\n\n"
            f"Вопрос пользователя: {query}\n\n"
            "Ответь, что в документах не удалось найти релевантную информацию."
        )

    context_blocks = []

    for chunk in chunks:
        context_blocks.append(
            f"[Источник: {chunk.source}, chunk: {chunk.chunk_index}]\n" f"{chunk.text}"
        )

    context = "\n\n".join(context_blocks)

    return (
        "Ты AI-ассистент для работы с технической и промышленной документацией.\n"
        "Отвечай только на основе найденного контекста.\n"
        "Если в контексте нет ответа, честно скажи, что информации недостаточно.\n"
        "Не выдумывай факты.\n\n"
        f"Контекст:\n{context}\n\n"
        f"Вопрос пользователя: {query}\n\n"
        "Ответ:"
    )
