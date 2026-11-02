def split_by_token_limit(text, tokenizer, max_tokens=1536):
    if max_tokens < 4:
        raise ValueError("Слишком маленький лимит токенов")

    parts = []
    start = 0

    while start < len(text):
        # Начальная оценка размера окна в символах.
        end = min(start + max_tokens * 4, len(text))

        # Уменьшаем окно, пока текст не поместится.
        while True:
            candidate = text[start:end]

            token_count = len(
                tokenizer(
                    candidate,
                    truncation=False,
                )["input_ids"]
            )

            if token_count <= max_tokens:
                break

            if end - start <= 1:
                raise ValueError("Один символ не помещается в лимит")

            end = start + (end - start) // 2

        # По возможности заканчиваем на переносе или пробеле.
        if end < len(text):
            boundary_start = start + (end - start) // 2

            boundary = text.rfind("\n", boundary_start, end)

            if boundary == -1:
                boundary = text.rfind(" ", boundary_start, end)

            if boundary != -1:
                end = boundary + 1

        # После изменения границы ещё раз проверяем длину.
        part = text[start:end]

        if len(tokenizer(part, truncation=False)["input_ids"]) > max_tokens:
            raise ValueError("Фрагмент превышает лимит")

        parts.append(part)
        start = end

    return parts

def build_pdf_chunks(pages, tokenizer, max_tokens=1536):
    chunks = []
    next_index = {}

    for page in pages:
        # Сомнительные страницы остаются в pages.jsonl,
        # но пока не используются для поиска.
        if page.needs_review:
            continue

        parts = split_by_token_limit(
            page.text,
            tokenizer,
            max_tokens=max_tokens,
        )

        offset = 0

        for part in parts:
            start = offset
            offset += len(part)

            if not part.strip():
                continue

            chunk_index = next_index.get(page.source, 0)

            chunks.append({
                "source": page.source,
                "chunk_index": chunk_index,
                "page_number": page.page_number,
                "text": part,
                "segments": [{
                    "kind": "pdf_page",
                    "page_number": page.page_number,
                    "start": start,
                    "end": offset,
                }],
            })

            next_index[page.source] = chunk_index + 1

    return chunks