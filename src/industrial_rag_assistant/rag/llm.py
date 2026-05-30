import requests

from industrial_rag_assistant.core.settings import settings
from industrial_rag_assistant.rag.answering import build_rag_prompt
from industrial_rag_assistant.rag.schemas import DocumentChunk


def generate_mock_answer(query: str, chunks: list[DocumentChunk]) -> str:
    if not chunks:
        return "В документах не удалось найти релевантную информацию для ответа."

    context = " ".join(chunk.text for chunk in chunks)

    return (
        "На основе найденного контекста: "
        f"{context}\n\n"
        "Источники указаны в блоке sources."
    )


def generate_ollama_answer(query: str, chunks: list[DocumentChunk]) -> str:
    prompt = build_rag_prompt(query=query, chunks=chunks)

    response = requests.post(
        url=f"{settings.ollama_url}/api/generate",
        json={
            "model": settings.ollama_model,
            "prompt": prompt,
            "system": "Ты отвечаешь только на русском языке. Отвечай кратко и по найденному контексту.",
            "stream": False,
            "think": False,
            "options": {
                "num_predict": 200,
            },
        },
        timeout=120,
    )
    response.raise_for_status()

    data = response.json()

    return str(data["response"]).strip()
