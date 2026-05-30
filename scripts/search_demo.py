from industrial_rag_assistant.rag.vector_store import search_similar_chunks


def main() -> None:
    results = search_similar_chunks(
        query="Какие средства защиты нужны сотруднику?",
        limit=2,
        score_threshold=0.6,
    )

    for result in results:
        print(
            f"chunk_index={result.chunk.chunk_index} "
            f"score={result.score:.3f} "
            f"text={result.chunk.text}"
        )


if __name__ == "__main__":
    main()
