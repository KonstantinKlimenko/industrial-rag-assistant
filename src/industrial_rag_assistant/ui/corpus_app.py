import sys
from pathlib import Path
import json

import streamlit as st


SRC_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC_DIR))

from industrial_rag_assistant.rag.service import answer_question
from industrial_rag_assistant.rag.corpus_search import CHUNKS_PATH


st.set_page_config(
    page_title="Industrial RAG",
    page_icon="🔎",
    layout="wide",
)

CORPUS_PATH = CHUNKS_PATH

CATALOG_PATH = (
    CORPUS_PATH.parents[2]
    / "catalog"
    / "document_titles.json"
)


@st.cache_data
def read_document_titles(path, modified_time):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


document_titles = {}

if CATALOG_PATH.is_file():
    document_titles = read_document_titles(
        str(CATALOG_PATH),
        CATALOG_PATH.stat().st_mtime_ns,
    )

@st.cache_data
def read_corpus_summary(path, modified_time):
    documents = set()
    fragment_count = 0

    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunk = json.loads(line)
                documents.add(chunk["source"])
                fragment_count += 1

    return sorted(documents), fragment_count


documents, fragment_count = read_corpus_summary(
    str(CORPUS_PATH),
    CORPUS_PATH.stat().st_mtime_ns,
)

with st.sidebar:
    st.title("Industrial RAG")
    st.caption("Ассистент по технической документации")
    st.divider()

    left, right = st.columns(2)

    left.metric("Документов", len(documents))
    right.metric("Фрагментов", fragment_count)

    with st.expander("Документы в библиотеке"):
        for document in documents:
            with st.expander(Path(document).stem):
                st.write(
                    document_titles.get(
                        document,
                        "Название пока не добавлено.",
                    )
                )

    st.divider()
    st.caption(
        "Задайте вопрос своими словами. "
        "Подтверждающие выдержки появятся рядом с ответом."
    )

st.caption("ПОИСК ПО БИБЛИОТЕКЕ ДОКУМЕНТОВ")
st.title("Найдите требование и его источник")
st.write(
    "Задайте вопрос — ассистент найдёт подходящие "
    "фрагменты и подготовит ответ с цитатами."
)

if "corpus_result" not in st.session_state:
    st.session_state.corpus_result = None

with st.form("question_form"):
    question = st.text_area(
        "Что нужно узнать?",
        placeholder=(
            "Например: в каких единицах указывать объём "
            "резервных ёмкостей в проекте водоснабжения?"
        ),
        height=120,
    )
    submitted = st.form_submit_button(
        "Найти ответ",
        type="primary",
    )

if submitted:
    st.session_state.corpus_result = None

    if not question.strip():
        st.warning("Введите вопрос.")
    else:
        try:
            with st.spinner("Ищу информацию и готовлю ответ…"):
                result = answer_question(question)

            st.session_state.corpus_result = result

        except Exception as error:
            st.error(f"Не удалось выполнить запрос: {error}")

result = st.session_state.corpus_result

if result is not None:
    st.subheader("Ответ")

    if result["technical_status"] == "failed":
        st.error("Ответ не прошёл проверку структуры или ссылок.")

        with st.expander("Причины"):
            for error in result["errors"]:
                st.write(error)
    else:
        if result["response_status"] == "answered":
            st.write(result["answer"])
        else:
            st.info(result["answer"])

        for number, citation in enumerate(
            result["citations"],
            start=1,
        ):
            title = (
                f"Подтверждение {number}: "
                f"{citation['document']}"
            )

            if citation.get("page_number") is not None:
                title += (
                    f" — стр. PDF {citation['page_number']}"
                )

            with st.expander(title):
                st.write(citation["quote"])

    timings = result["timings"]

    st.caption(
        f"Время обработки: {timings['total_seconds']:.1f} с"
    )