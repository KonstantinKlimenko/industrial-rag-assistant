import json
from functools import lru_cache
from pathlib import Path
import os

import torch
from sentence_transformers import CrossEncoder

import numpy as np

from industrial_rag_assistant.core.settings import settings
from industrial_rag_assistant.rag.bm25 import BM25Index
from industrial_rag_assistant.rag.embeddings import embed_text, get_embeddings_model
from industrial_rag_assistant.rag.vector_store import get_qdrant_client


PROJECT_DIR = Path(__file__).resolve().parents[3]
CHUNKS_PATH = (
    PROJECT_DIR / "data" / "processed" / "corpus_v2" / "chunks.jsonl"
)


@lru_cache(maxsize=1)
def get_corpus_index():
    with CHUNKS_PATH.open(encoding="utf-8") as file:
        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    positions = {
        (chunk["source"], chunk["chunk_index"]): index
        for index, chunk in enumerate(chunks)
    }

    if len(positions) != len(chunks):
        raise ValueError("Повторяются идентификаторы фрагментов")

    bm25 = BM25Index([
        chunk["text"]
        for chunk in chunks
    ])

    return chunks, positions, bm25


def retrieve_candidates(
    question: str,
    candidate_count: int = 20,
) -> list[dict]:
    if not question.strip():
        raise ValueError("Вопрос пустой")

    if candidate_count < 1:
        raise ValueError("Количество кандидатов должно быть положительным")

    chunks, positions, bm25 = get_corpus_index()
    client = get_qdrant_client()

    # Первый независимый поиск — по векторам в Qdrant.
    dense_response = client.query_points(
        collection_name=settings.qdrant_collection,
        query=embed_text(question),
        limit=candidate_count,
        with_payload=True,
    )

    dense_order = []
    dense_scores = {}

    for point in dense_response.points:
        payload = point.payload or {}
        key = (
            payload["source"],
            int(payload["chunk_index"]),
        )

        if key not in positions:
            raise ValueError(
                f"Qdrant и локальный корпус не совпадают: {key}"
            )

        index = positions[key]
        dense_order.append(index)
        dense_scores[index] = float(point.score)

    # Второй независимый поиск — по словам во всём корпусе.
    lexical_scores = bm25.score(question)

    lexical_order = [
        int(index)
        for index in np.argsort(lexical_scores)[::-1]
        if lexical_scores[index] > 0
    ][:candidate_count]

    # RRF объединяет места, а не несопоставимые оценки.
    fusion_scores = {}

    for ranking in (dense_order, lexical_order):
        for position, index in enumerate(ranking, start=1):
            fusion_scores[index] = (
                fusion_scores.get(index, 0.0)
                + 1 / (60 + position)
            )

    selected_indices = sorted(
        fusion_scores,
        key=lambda index: (-fusion_scores[index], index),
    )[:candidate_count]

    return [
        {
            **chunks[index],
            "dense_score": dense_scores.get(index),
            "bm25_score": float(lexical_scores[index]),
            "fusion_score": fusion_scores[index],
        }
        for index in selected_indices
    ]

@lru_cache(maxsize=1)
def get_corpus_reranker() -> CrossEncoder:
    model_path = os.getenv("RERANKER_MODEL_PATH")

    if not model_path or not Path(model_path).is_dir():
        raise ValueError(
            "Укажи RERANKER_MODEL_PATH — папку скачанного reranker"
        )

    return CrossEncoder(
        model_path,
        max_length=2048,
        device="cuda",
        automodel_args={"torch_dtype": torch.float16},
    )


def search_corpus(
    question: str,
    limit: int = 3,
    candidate_count: int = 20,
) -> list[dict]:
    if not question.strip():
        raise ValueError("Вопрос пустой")

    if not 1 <= limit <= candidate_count:
        raise ValueError(
            "Нужно: 1 <= limit <= candidate_count"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Для этой конфигурации поиска требуется CUDA"
        )

    embedding_model = None
    reranker = None

    try:
        reranker = get_corpus_reranker()
        embedding_model = get_embeddings_model()

        embedding_model.to("cuda")

        candidates = retrieve_candidates(
            question,
            candidate_count=candidate_count,
        )

        if not candidates:
            return []

        pairs = [
            (question, chunk["text"])
            for chunk in candidates
        ]

        for chunk, pair in zip(candidates, pairs):
            pair_length = len(
                reranker.tokenizer(
                    pair[0],
                    pair[1],
                    truncation=False,
                )["input_ids"]
            )

            if pair_length > reranker.max_length:
                raise ValueError(
                    f"Превышен лимит reranker: "
                    f"{chunk['source']}, "
                    f"фрагмент {chunk['chunk_index']}, "
                    f"{pair_length} токенов"
                )

        scores = reranker.predict(
            pairs,
            batch_size=1,
            show_progress_bar=False,
        )

        results = [
            {
                **chunk,
                "rerank_score": float(score),
            }
            for chunk, score in zip(candidates, scores)
        ]

        results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        return results[:limit]

    finally:
        if embedding_model is not None:
            embedding_model.to("cpu")

        if reranker is not None:
            reranker.model.to("cpu")

        torch.cuda.empty_cache()