import faulthandler
import os
import ssl
import sys
from pathlib import Path

import requests


PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

# Эти переменные должны быть заданы до импорта ML-библиотек.
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

os.environ.setdefault(
    "EMBEDDING_MODEL_PATH",
    r"E:\Temp\RAG\models\bge-m3",
)
os.environ.setdefault(
    "RERANKER_MODEL_PATH",
    r"E:\Temp\RAG\models\bge-reranker-v2-m3",
)

from industrial_rag_assistant.core.settings import settings


def check_services():
    corpus_path = (
        PROJECT_DIR / "data" / "processed"
        / "corpus_v2" / "chunks.jsonl"
    )

    if not corpus_path.is_file():
        raise RuntimeError(f"Не найден корпус: {corpus_path}")

    for name in ("EMBEDDING_MODEL_PATH", "RERANKER_MODEL_PATH"):
        path = Path(os.environ[name])

        if not path.is_dir():
            raise RuntimeError(f"Не найдена папка модели: {path}")

    response = requests.get(
        f"{settings.qdrant_url}/collections/"
        f"{settings.qdrant_collection}",
        timeout=10,
    )
    response.raise_for_status()
    collection = response.json()["result"]

    with corpus_path.open(encoding="utf-8") as file:
        chunk_count = sum(bool(line.strip()) for line in file)

    if collection["points_count"] != chunk_count:
        raise RuntimeError(
            "Количество точек Qdrant не совпадает с корпусом: "
            f"{collection['points_count']} / {chunk_count}"
        )

    response = requests.get(
        f"{settings.ollama_url}/api/tags",
        timeout=10,
    )
    response.raise_for_status()

    model_names = {
        model["name"]
        for model in response.json()["models"]
    }

    if settings.ollama_model not in model_names:
        raise RuntimeError(
            f"В Ollama не найдена модель: {settings.ollama_model}"
        )

    print("Коллекция:", settings.qdrant_collection, flush=True)
    print("Фрагментов:", chunk_count, flush=True)
    print("Проверка сервисов пройдена", flush=True)


def prepare_libraries():
    # Обход ошибки чтения системного хранилища сертификатов.
    # Проверка HTTPS-сертификатов остаётся включённой.
    import certifi

    def load_certifi_certs(self, purpose=ssl.Purpose.SERVER_AUTH):
        self.load_verify_locations(cafile=certifi.where())

    ssl.SSLContext.load_default_certs = load_certifi_certs

    # Временный обход наблюдаемого сбоя порядка импортов.
    # Веса моделей здесь не загружаются.
    import pyarrow
    import torch
    from sentence_transformers import CrossEncoder

    if not torch.cuda.is_available():
        raise RuntimeError("Для текущего режима поиска нужна CUDA")

    torch.set_num_threads(2)
    print("Библиотеки загружены, CUDA доступна", flush=True)


def main():
    faulthandler.enable()

    print("Python:", sys.executable, flush=True)
    check_services()
    prepare_libraries()

    # Streamlit сможет найти настройки проекта независимо
    # от того, из какой папки была выполнена команда.
    os.chdir(PROJECT_DIR)

    app_path = (
        SRC_DIR / "industrial_rag_assistant"
        / "ui" / "corpus_app.py"
    )

    sys.argv = [
        "streamlit",
        "run",
        str(app_path),
        "--server.address", "127.0.0.1",
        "--server.port", "8501",
        "--server.headless", "false",
        "--browser.gatherUsageStats", "false",
    ]

    from streamlit.web.cli import main as streamlit_main

    return streamlit_main()


if __name__ == "__main__":
    raise SystemExit(main())