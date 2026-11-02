import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


PROJECT_DIR = Path(__file__).resolve().parents[1]


def main():
    processed_dir = PROJECT_DIR / "data" / "processed"
    chunks_path = processed_dir / "pdf_chunks_v1.jsonl"
    vectors_path = processed_dir / "pdf_chunks_v1.npy"

    if vectors_path.exists():
        raise FileExistsError(
            f"Векторы уже сохранены: {vectors_path}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("Видеокарта CUDA недоступна")

    torch.set_num_threads(2)

    with chunks_path.open(encoding="utf-8") as file:
        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if not chunks:
        raise ValueError("Файл фрагментов пуст")

    texts = [chunk["text"] for chunk in chunks]

    print("Загружаем BGE-M3...", flush=True)

    model = SentenceTransformer(
        r"E:\Temp\RAG\models\bge-m3",
        device="cuda",
    )

    # Проверяем именно токенизатор embedding-модели:
    # его подсчёт может отличаться от токенизатора reranker.
    for chunk in chunks:
        length = len(model.tokenizer(
            chunk["text"],
            truncation=False,
        )["input_ids"])

        if length > model.max_seq_length:
            raise ValueError(
                f"Слишком длинный фрагмент: "
                f"{chunk['source']}, "
                f"страница {chunk['page_number']}"
            )

    print("Кодируем фрагментов:", len(texts), flush=True)

    torch.cuda.synchronize()
    started = perf_counter()

    vectors = model.encode(
        texts,
        batch_size=1,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    torch.cuda.synchronize()
    elapsed = perf_counter() - started

    vectors = vectors.astype(np.float32, copy=False)

    if vectors.shape != (len(chunks), 1024):
        raise ValueError(
            f"Неожиданная форма массива: {vectors.shape}"
        )

    if not np.isfinite(vectors).all():
        raise ValueError("Векторы содержат NaN или бесконечность")

    with vectors_path.open("xb") as file:
        np.save(file, vectors, allow_pickle=False)

    print("\nФорма массива:", vectors.shape)
    print(f"Время кодирования: {elapsed:.1f} с")
    print(f"Размер массива: {vectors.nbytes / 1024**2:.2f} МиБ")
    print("Сохранено:", vectors_path)


if __name__ == "__main__":
    main()