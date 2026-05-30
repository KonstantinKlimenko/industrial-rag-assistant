import argparse

from industrial_rag_assistant.rag.llm import generate_ollama_answer
from industrial_rag_assistant.rag.vector_store import search_similar_chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask a question over indexed documents."
    )
    parser.add_argument("query")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--keyword-boost", type=float, default=0.0)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    results = search_similar_chunks(
        query=args.query,
        limit=args.limit,
        score_threshold=args.score_threshold,
        keyword_boost=args.keyword_boost,
    )

    chunks = [result.chunk for result in results]

    answer = generate_ollama_answer(
        query=args.query,
        chunks=chunks,
    )

    print(f"Question: {args.query}")
    print(f"Answer: {answer}")

    print("Sources:")
    for result in results:
        preview = result.chunk.text[:250].replace("\n", " ")

        print(
            f"- {result.chunk.source}, "
            f"chunk={result.chunk.chunk_index}, "
            f"score={result.score:.3f}, "
            f"text={preview}..."
        )


if __name__ == "__main__":
    main()
