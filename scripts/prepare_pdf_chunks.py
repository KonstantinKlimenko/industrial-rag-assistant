import json
import sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from industrial_rag_assistant.rag.schemas import DocumentPage
from industrial_rag_assistant.rag.token_chunker import build_pdf_chunks


def main():
    processed_dir = PROJECT_DIR / "data" / "processed"
    input_path = processed_dir / "pdf_text_v1" / "pages.jsonl"
    output_path = processed_dir / "pdf_chunks_v1.jsonl"

    if output_path.exists():
        raise FileExistsError(f"Результат уже существует: {output_path}")

    with input_path.open(encoding="utf-8") as file:
        pages = [
            DocumentPage.model_validate_json(line)
            for line in file
            if line.strip()
        ]

    tokenizer = AutoTokenizer.from_pretrained(
        r"E:\Temp\RAG\models\bge-reranker-v2-m3",
        local_files_only=True,
    )

    chunks = build_pdf_chunks(
        pages,
        tokenizer,
        max_tokens=1536,
    )

    if not chunks:
        raise ValueError("Не получено ни одного фрагмента")

    pages_by_key = {
        (page.source, page.page_number): page
        for page in pages
    }

    token_lengths = []

    for chunk in chunks:
        page = pages_by_key[
            (chunk["source"], chunk["page_number"])
        ]
        segment = chunk["segments"][0]

        original_text = page.text[
            segment["start"]:segment["end"]
        ]

        if chunk["text"] != original_text:
            raise ValueError("Текст фрагмента отличается от исходного")

        length = len(tokenizer(
            chunk["text"],
            truncation=False,
        )["input_ids"])

        if length > 1536:
            raise ValueError("Превышен лимит токенов")

        token_lengths.append(length)

    with output_path.open("x", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    counts = Counter(chunk["source"] for chunk in chunks)

    for source, count in counts.items():
        print(f"{source}: {count} фрагментов")

    print("\nВсего документов:", len(counts))
    print("Всего фрагментов:", len(chunks))
    print("Пропущено страниц с отметкой:", sum(
        page.needs_review for page in pages
    ))
    print("Максимум токенов:", max(token_lengths))
    print("Фрагменты совпадают с исходными участками страниц")
    print("Сохранено:", output_path)


if __name__ == "__main__":
    main()