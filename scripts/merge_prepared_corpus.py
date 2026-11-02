import json
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "processed"


def main():
    output_dir = DATA_DIR / "corpus_v2"

    if output_dir.exists():
        raise FileExistsError(
            f"Папка результата уже существует: {output_dir}"
        )

    all_chunks = []
    vector_parts = []

    for name in ("docx_chunks_baseline", "pdf_chunks_v1"):
        with (DATA_DIR / f"{name}.jsonl").open(
            encoding="utf-8"
        ) as file:
            chunks = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        vectors = np.load(
            DATA_DIR / f"{name}.npy",
            allow_pickle=False,
        )

        if not chunks or vectors.shape != (len(chunks), 1024):
            raise ValueError(
                f"Фрагменты и векторы не совпадают: {name}"
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                f"Некорректные числа в векторах: {name}"
            )

        all_chunks.extend(chunks)
        vector_parts.append(vectors)

    keys = [
        (chunk["source"], chunk["chunk_index"])
        for chunk in all_chunks
    ]

    if len(keys) != len(set(keys)):
        raise ValueError("Повторяются идентификаторы фрагментов")

    all_vectors = np.concatenate(vector_parts, axis=0)

    output_dir.mkdir()

    with (output_dir / "chunks.jsonl").open(
        "x",
        encoding="utf-8",
    ) as file:
        for chunk in all_chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    with (output_dir / "vectors.npy").open("xb") as file:
        np.save(file, all_vectors, allow_pickle=False)

    print("Документов:", len({
        chunk["source"] for chunk in all_chunks
    }))
    print("Фрагментов:", len(all_chunks))
    print("Форма массива:", all_vectors.shape)
    print("Сохранено:", output_dir)


if __name__ == "__main__":
    main()