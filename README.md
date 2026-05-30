# Industrial RAG Assistant

Локальный RAG-ассистент для поиска ответов по технической и промышленной
документации на русском языке.

Проект показывает production-like подход к RAG-системе: загрузка `.txt`/`.pdf`
документов, нарезка текста на фрагменты, построение embeddings, хранение векторов
в Qdrant, гибридный retrieval и генерация ответа локальной LLM через Ollama.

## Зачем Нужен Проект

В промышленной и инженерной среде часто есть регламенты, ГОСТы, инструкции,
техническая документация и внутренние PDF-файлы. Вручную искать нужный пункт
неудобно, поэтому пользователь задает вопрос обычным языком:

```text
Какие средства относятся к СИЗ головы?
```

Система делает три шага:

1. Находит релевантные фрагменты в проиндексированных документах.
2. Передает найденный контекст в LLM.
3. Возвращает краткий ответ и список источников.

## Что Реализовано

- FastAPI backend.
- Streamlit UI для локальной демонстрации.
- Загрузка `.txt` и `.pdf` документов.
- Извлечение текста из PDF через `pypdf`.
- Нарезка текста на chunks с overlap.
- Embeddings через `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
- Qdrant в Docker для хранения и поиска векторов.
- Гибридный retrieval: semantic search + keyword boost.
- Score threshold для отсечения слабых результатов.
- Генерация ответа через локальную Ollama-модель `qwen3.5:4b`.
- API endpoints для индексации документов и вопрос-ответ сценария.
- CLI-скрипты для ingestion, поиска, вопрос-ответ сценария и оценки retrieval.
- Retrieval evaluation dataset.
- Unit/integration tests.
- Docker Compose для API и Qdrant.

## Архитектура

```text
PDF/TXT document
    -> text loader
    -> chunker
    -> sentence-transformers embeddings
    -> Qdrant vector store
    -> retrieval by user query
    -> RAG prompt
    -> Ollama / qwen3.5:4b
    -> answer + sources
```

Основные директории:

```text
src/industrial_rag_assistant/
  api/        FastAPI endpoints и Pydantic-схемы
  core/       настройки проекта
  rag/        loaders, chunking, embeddings, retrieval, Qdrant, LLM
  ui/         Streamlit-интерфейс
data/
  raw/        локальные документы для индексации
  eval/       вопросы для оценки retrieval
scripts/      CLI-скрипты
tests/        тесты
```

## Локальный Запуск API

Проект разрабатывается в conda-окружении `ml`.

```powershell
conda activate ml
cd "D:\Jupiter project\industrial-rag-assistant"
$env:PYTHONPATH = "src"
python -m uvicorn --app-dir src industrial_rag_assistant.api.main:app --reload
```

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

Если обычный PowerShell не переключает Python на окружение `ml`, можно запускать
интерпретатор явно:

```powershell
D:\Anaconda\envs\ml\python.exe -m uvicorn --app-dir src industrial_rag_assistant.api.main:app --reload
```

## Streamlit UI

Локальный интерфейс позволяет выбрать документ из `data/raw`, проиндексировать его,
задать вопрос и посмотреть найденные источники.

```powershell
conda activate ml
cd "D:\Jupiter project\industrial-rag-assistant"
$env:PYTHONPATH = "src"
streamlit run src/industrial_rag_assistant/ui/app.py
```

Для нормативных PDF хорошо стартовать с параметров:

```text
chunk_size = 900
chunk_overlap = 150
keyword_boost = 0.4
```

## Docker Запуск

API и Qdrant можно поднять через Docker Compose:

```powershell
docker compose up -d qdrant api
```

Проверка API:

```text
http://localhost:8000/health
```

Swagger UI:

```text
http://localhost:8000/docs
```

Qdrant dashboard:

```text
http://localhost:6333/dashboard
```

Ollama запускается на хост-машине, а API-контейнер обращается к ней через:

```text
http://host.docker.internal:11434
```

## Ollama

Для генерации ответа используется локальная модель:

```text
qwen3.5:4b
```

Проверка Ollama:

```text
http://localhost:11434
```

Ожидаемый ответ:

```text
Ollama is running
```

Проверка установленных моделей:

```powershell
& "C:\Users\Konstantin\AppData\Local\Programs\Ollama\ollama.exe" list
```

## Основной API Flow

Индексация документа:

```http
POST /documents/ingest
```

```json
{
  "file_path": "data/raw/ГОСТ-Р-59123-2020-ССБТ.-СИЗ-Общин-требования-и-классификация.pdf",
  "chunk_size": 900,
  "chunk_overlap": 150
}
```

Пример ответа:

```json
{
  "indexed_chunks": 17,
  "collection": "industrial_documents"
}
```

Вопрос к ассистенту:

```http
POST /ask
```

```json
{
  "query": "Какие средства относятся к СИЗ головы?",
  "limit": 3,
  "score_threshold": 0.0,
  "keyword_boost": 0.4
}
```

Пример ответа:

```json
{
  "answer": "К СИЗ головы относятся защитные каски, защитные шлемы, защитные каскетки, подшлемники, шапки, береты, косынки, бейсболки и другие головные уборы, а также накомарники и наголовные сетки.",
  "sources": [
    {
      "source": "data/raw/ГОСТ-Р-59123-2020-ССБТ.-СИЗ-Общин-требования-и-классификация.pdf",
      "chunk_index": 12,
      "score": 0.91,
      "text": "..."
    }
  ]
}
```

`keyword_boost` добавляет к semantic score бонус за совпадение ключевых слов:

```text
final_score = qdrant_score + keyword_boost * keyword_overlap
```

Поэтому итоговый score может быть больше `1.0`.

## CLI Flow

Индексация PDF:

```powershell
$env:PYTHONPATH = "src"
python scripts/ingest_file.py "data/raw/ГОСТ-Р-59123-2020-ССБТ.-СИЗ-Общин-требования-и-классификация.pdf" --chunk-size 900 --chunk-overlap 150
```

Вопрос через CLI:

```powershell
$env:PYTHONPATH = "src"
python scripts/ask.py "Какие средства относятся к СИЗ головы?" --limit 3 --score-threshold 0.0 --keyword-boost 0.4
```

Оценка retrieval:

```powershell
$env:PYTHONPATH = "src"
python scripts/evaluate_retrieval.py --limit 3 --score-threshold 0.0 --keyword-boost 0.4
```

## Retrieval Evaluation

Для проверки поиска используется небольшой набор вопросов:

```text
data/eval/retrieval_questions.json
```

Текущий evaluation-набор построен по документу:

```text
ГОСТ Р 59123-2020. ССБТ. Средства индивидуальной защиты.
Общие требования и классификация.
```

Результаты на текущей версии:

```text
Semantic search only:
Top-1 accuracy: 28.57%
Top-3 accuracy: 57.14%

Semantic search + keyword boost:
Top-1 accuracy: 42.86%
Top-3 accuracy: 85.71%
```

Вывод: базовый RAG уже находит нужные фрагменты в Top-3, но для длинных нормативных
PDF качество Top-1 ограничено простой нарезкой текста на chunks фиксированной длины.
В таких документах много повторяющихся заголовков, ссылок, служебных фраз и соседних
разделов, поэтому следующий инженерный шаг - section-aware chunking.

Мы намеренно не делаем очистку, жестко подогнанную под один конкретный ГОСТ. Более
правильное улучшение - универсальная нарезка по структуре документа: разделам,
подразделам, пунктам и спискам.

## Тесты

```powershell
conda activate ml
cd "D:\Jupiter project\industrial-rag-assistant"
$env:PYTHONPATH = "src"
python -m unittest discover -s tests
```

Если embedding-модель уже скачана в локальный кэш, можно включить offline-режим:

```powershell
$env:HF_HUB_OFFLINE = "1"
python -m unittest discover -s tests
```

## Ограничения

- `pypdf` извлекает текст, но не сохраняет полноценную структуру сложных таблиц.
- Простая нарезка по длине может разрывать логические разделы документа.
- Для нормативных документов лучше добавить section-aware chunking.
- Исходные PDF могут иметь ограничения по распространению, поэтому перед публикацией
  репозитория стоит проверить, можно ли коммитить конкретные документы в `data/raw`.

## Следующие Шаги

- Section-aware chunking для ГОСТов, регламентов и инструкций.
- Сохранение метаданных разделов: номер пункта, заголовок, страница.
- Улучшение evaluation-набора.
- Отдельный Docker-сервис для UI.
- Более аккуратная работа с таблицами в PDF.
