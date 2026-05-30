import argparse
import json
from pathlib import Path

from industrial_rag_assistant.rag.vector_store import search_similar_chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality.")
    parser.add_argument(
        "--questions-path",
        type=Path,
        default=Path("data/eval/retrieval_questions.json"),
    )
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--score-threshold", type=float, default=0.0)
    parser.add_argument("--keyword-boost", type=float, default=0.0)

    return parser.parse_args()


def load_questions(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def is_expected_result(result, expected_source: str, expected_chunk_index: int) -> bool:
    return (
        result.chunk.source == expected_source
        and result.chunk.chunk_index == expected_chunk_index
    )


def main() -> None:
    args = parse_args()
    questions = load_questions(args.questions_path)

    top_1_hits = 0
    top_k_hits = 0

    for item in questions:
        query = item["query"]
        expected_source = item["expected_source"]
        expected_chunk_index = item["expected_chunk_index"]

        results = search_similar_chunks(
            query=query,
            limit=args.limit,
            score_threshold=args.score_threshold,
            keyword_boost=args.keyword_boost,
        )

        top_1_match = bool(results) and is_expected_result(
            results[0],
            expected_source=expected_source,
            expected_chunk_index=expected_chunk_index,
        )

        top_k_match = any(
            is_expected_result(
                result,
                expected_source=expected_source,
                expected_chunk_index=expected_chunk_index,
            )
            for result in results
        )

        top_1_hits += int(top_1_match)
        top_k_hits += int(top_k_match)

        status = "OK" if top_k_match else "MISS"
        top_result = (
            f"{results[0].chunk.source}#chunk={results[0].chunk.chunk_index}"
            if results
            else "no results"
        )

        print(f"[{status}] {query}")
        print(f"  expected: {expected_source}#chunk={expected_chunk_index}")
        print(f"  top:      {top_result}")

    total = len(questions)

    print()
    print(f"Questions: {total}")
    print(f"Top-1 accuracy: {top_1_hits / total:.2%}")
    print(f"Top-{args.limit} accuracy: {top_k_hits / total:.2%}")


if __name__ == "__main__":
    main()
