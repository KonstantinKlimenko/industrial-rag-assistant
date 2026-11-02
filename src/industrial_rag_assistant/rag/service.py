from threading import Lock
from time import perf_counter

import requests

from industrial_rag_assistant.core.settings import settings
from industrial_rag_assistant.rag.corpus_answering import (
    generate_corpus_answer,
)
from industrial_rag_assistant.rag.corpus_search import search_corpus


_request_lock = Lock()


def prepare_ollama_for_search():
    response = requests.get(
        f"{settings.ollama_url}/api/ps",
        timeout=10,
    )
    response.raise_for_status()

    loaded_models = response.json().get("models", [])

    other_models = [
        model["name"]
        for model in loaded_models
        if model["name"] != settings.ollama_model
    ]

    if other_models:
        raise RuntimeError(
            "В Ollama загружены другие модели: "
            + ", ".join(other_models)
            + ". Освободи их перед GPU-поиском."
        )

    if loaded_models:
        response = requests.post(
            f"{settings.ollama_url}/api/generate",
            json={
                "model": settings.ollama_model,
                "keep_alive": 0,
            },
            timeout=60,
        )
        response.raise_for_status()


def answer_question(question: str) -> dict:
    question = question.strip()

    if not question:
        raise ValueError("Вопрос пустой")

    with _request_lock:
        started = perf_counter()

        prepare_ollama_for_search()
        preparation_seconds = perf_counter() - started

        search_started = perf_counter()

        sources = search_corpus(
            question,
            limit=3,
            candidate_count=20,
        )

        search_seconds = perf_counter() - search_started

        # search_corpus уже перенесла поисковые модели в RAM.
        result = generate_corpus_answer(question, sources)

        result["sources"] = sources
        result["timings"] = {
            "preparation_seconds": preparation_seconds,
            "search_seconds": search_seconds,
            "generation_seconds": result.get("generation_seconds", 0),
            "total_seconds": perf_counter() - started,
        }

        return result