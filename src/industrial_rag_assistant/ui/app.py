from pathlib import Path

import streamlit as st

from industrial_rag_assistant.rag.ingestion import ingest_document
from industrial_rag_assistant.rag.llm import generate_ollama_answer
from industrial_rag_assistant.rag.vector_store import (
    search_similar_chunks,
    upsert_chunks,
)

RAW_DATA_DIR = Path("data/raw")


st.set_page_config(
    page_title="Industrial RAG Assistant",
    page_icon="🔎",
    layout="wide",
)


st.title("Industrial RAG Assistant")

st.caption(
    "RAG-ассистент для поиска ответов по локальным TXT/PDF-документам "
    "с Qdrant, embeddings и Ollama."
)


with st.sidebar:
    st.header("Индексация")

    files = sorted(
        path
        for path in RAW_DATA_DIR.iterdir()
        if path.suffix.lower() in {".txt", ".pdf", ".docx"}
    )

    selected_file = st.selectbox(
        "Документ",
        options=files,
        format_func=lambda path: path.name,
    )

    chunk_size = st.number_input(
        "Chunk size",
        min_value=100,
        max_value=2000,
        value=900,
        step=50,
    )

    chunk_overlap = st.number_input(
        "Chunk overlap",
        min_value=0,
        max_value=500,
        value=150,
        step=10,
    )

    if st.button("Индексировать", type="primary"):
        chunks = ingest_document(
            file_path=selected_file,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        upsert_chunks(chunks)
        st.success(f"Проиндексировано chunks: {len(chunks)}")


st.subheader("Вопрос")

query = st.text_area(
    "Введите вопрос по проиндексированным документам",
    value="Какие средства относятся к СИЗ головы?",
    height=100,
)

col_1, col_2, col_3 = st.columns(3)

with col_1:
    limit = st.slider("Количество источников", min_value=1, max_value=10, value=3)

with col_2:
    score_threshold = st.slider(
        "Score threshold",
        min_value=0.0,
        max_value=1.5,
        value=0.0,
        step=0.05,
    )

with col_3:
    keyword_boost = st.slider(
        "Keyword boost",
        min_value=0.0,
        max_value=1.0,
        value=0.4,
        step=0.05,
    )


if st.button("Спросить", type="primary"):
    if not query.strip():
        st.warning("Введите вопрос.")
    else:
        with st.spinner("Ищу релевантные фрагменты и генерирую ответ..."):
            results = search_similar_chunks(
                query=query,
                limit=limit,
                score_threshold=score_threshold,
                keyword_boost=keyword_boost,
            )

            chunks = [result.chunk for result in results]

            answer = generate_ollama_answer(
                query=query,
                chunks=chunks,
            )

        st.subheader("Ответ")
        st.write(answer)

        st.subheader("Источники")

        if not results:
            st.info("Релевантные источники не найдены.")
        else:
            for result in results:
                with st.expander(
                    f"{result.chunk.source} | chunk={result.chunk.chunk_index} | score={result.score:.3f}"
                ):
                    st.write(result.chunk.text)
