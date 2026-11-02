import argparse
import os
import sys
from pathlib import Path
from time import perf_counter


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

# Задаём настройки до импорта моделей.
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["EMBEDDING_MODEL_PATH"] = r"E:\Temp\RAG\models\bge-m3"
os.environ["RERANKER_MODEL_PATH"] = (
    r"E:\Temp\RAG\models\bge-reranker-v2-m3"
)

from industrial_rag_assistant.core.settings import settings
from industrial_rag_assistant.rag.service import answer_question


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    args = parser.parse_args()

    print("Коллекция:", settings.qdrant_collection)

    if settings.qdrant_collection != "industrial_corpus_bge_m3_v2":
        raise ValueError(
            "Выбрана другая коллекция. Проверь настройки "
            "и переменную окружения QDRANT_COLLECTION."
        )

    started = perf_counter()

    result = answer_question(args.question)

    print("\nТехническая проверка:", result["technical_status"])
    print("Статус ответа:", result["response_status"])

    if result["technical_status"] == "failed":
        print("Ответ не прошёл техническую проверку.")

        for error in result["errors"]:
            print("-", error)
    else:
        print("\nОтвет:")
        print(result["answer"])

        for citation in result["citations"]:
            print("\nПодтверждение:", citation["quote"])
            print("Документ:", citation["document"])
            print("Фрагмент:", citation["chunk_index"])
            if citation.get("page_number") is not None:
                print("Страница PDF:", citation["page_number"])

    print("\nВремя этапов:")

    for stage, seconds in result["timings"].items():
        print(f"{stage}: {seconds:.2f} с")


if __name__ == "__main__":
    main()