FROM python:3.11-slim

WORKDIR /app

ENV PYTHONPATH=/app/src
ENV HF_HOME=/app/.cache/huggingface

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY data ./data

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[rag]"

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "--app-dir", "src", "industrial_rag_assistant.api.main:app", "--host", "0.0.0.0", "--port", "8000"]