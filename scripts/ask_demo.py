from industrial_rag_assistant.rag.llm import generate_ollama_answer
from industrial_rag_assistant.rag.vector_store import search_similar_chunks


def main() -> None:
    query = "Какие средства индивидуальной защиты нужны сотруднику?"

    results = search_similar_chunks(
        query=query,
        limit=1,
        score_threshold=0.6,
    )

    chunks = [result.chunk for result in results]

    answer = generate_ollama_answer(
        query=query,
        chunks=chunks,
    )

    print(f"Question: {query}")
    print(f"Answer: {answer}")

    print("Sources:")
    for result in results:
        print(
            f"- {result.chunk.source}, "
            f"chunk={result.chunk.chunk_index}, "
            f"score={result.score:.3f}"
        )


if __name__ == "__main__":
    main()
