import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "processed" /"corpus_v2"

COLLECTION = "industrial_corpus_bge_m3_v2"
BATCH_SIZE = 64


def main():
    with (DATA_DIR / "chunks.jsonl").open(
        encoding="utf-8"
    ) as file:
        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    vectors = np.load(
        DATA_DIR / "vectors.npy",
        allow_pickle=False,
    )

    if not chunks or vectors.shape != (len(chunks), 1024):
        raise ValueError("Фрагменты и размеры векторов не совпадают")

    if not np.isfinite(vectors).all():
        raise ValueError("В векторах есть некорректные числа")

    keys = [
        (chunk["source"], chunk["chunk_index"])
        for chunk in chunks
    ]

    if len(keys) != len(set(keys)):
        raise ValueError("Повторяются идентификаторы фрагментов")

    client = QdrantClient(
        url="http://127.0.0.1:6333",
        timeout=60,
    )

    # Этот скрипт создаёт отдельный снимок подготовленного корпуса.
    if client.collection_exists(COLLECTION):
        raise RuntimeError(
            f"Коллекция {COLLECTION} уже существует. "
            "Сначала проверь её состояние; перезапись отключена."
        )

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(
            size=1024,
            distance=Distance.COSINE,
        ),
    )

    for start in range(0, len(chunks), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(chunks))
        points = []

        for index in range(start, stop):
            chunk = chunks[index]

            point_id = str(uuid5(
                NAMESPACE_URL,
                json.dumps(
                    [COLLECTION, chunk["source"], chunk["chunk_index"]],
                    ensure_ascii=False,
                ),
            ))

            points.append(PointStruct(
                id=point_id,
                vector=vectors[index].tolist(),
                payload=chunk,
            ))

        client.upsert(
            collection_name=COLLECTION,
            points=points,
            wait=True,
        )

        print(f"Записано: {stop}/{len(chunks)}", flush=True)

    stored_count = client.count(
        collection_name=COLLECTION,
        exact=True,
    ).count

    if stored_count != len(chunks):
        raise RuntimeError(
            f"Ожидалось {len(chunks)} точек, получено {stored_count}"
        )

    print("Коллекция:", COLLECTION)
    print("Всего точек:", stored_count)


if __name__ == "__main__":
    main()