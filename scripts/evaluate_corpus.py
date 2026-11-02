import json
from datetime import datetime
from time import perf_counter

from run_app import PROJECT_DIR, check_services, prepare_libraries


def has_reference(chunk, case):
    return any(
        chunk["source"] == reference["source"]
        and all(
            anchor in chunk["text"]
            for anchor in reference["anchors"]
        )
        for reference in case["references"]
    )


def main():
    eval_dir = PROJECT_DIR / "data" / "eval"
    dataset_path = eval_dir / "retrieval_cases_v2.json"

    dataset = json.loads(
        dataset_path.read_text(encoding="utf-8")
    )

    check_services()
    prepare_libraries()

    # Импортируем после подготовки нативных библиотек.
    from industrial_rag_assistant.core.settings import settings
    from industrial_rag_assistant.rag.corpus_search import search_corpus
    from industrial_rag_assistant.rag.service import (
        prepare_ollama_for_search,
    )

    prepare_ollama_for_search()
    results = []

    for case in dataset["answerable"]:
        started = perf_counter()

        ranked = search_corpus(
            case["question"],
            candidate_count=20,
            limit=20,
        )

        elapsed = perf_counter() - started

        position = next(
            (
                place
                for place, chunk in enumerate(ranked, start=1)
                if has_reference(chunk, case)
            ),
            None,
        )

        results.append({
            "id": case["id"],
            "question": case["question"],
            "reference_position": position,
            "elapsed_seconds": elapsed,
            "ranking": [
                {
                    "source": chunk["source"],
                    "chunk_index": chunk["chunk_index"],
                    "page_number": chunk.get("page_number"),
                    "rerank_score": chunk["rerank_score"],
                }
                for chunk in ranked
            ],
        })

        print(
            f"{case['id']}: место подтверждения — {position}"
            f" | {elapsed:.2f} с",
            flush=True,
        )

    positions = [
        item["reference_position"]
        for item in results
    ]

    summary = {
        "questions": len(results),
        "top_20": sum(p is not None for p in positions),
        "top_3": sum(
            p is not None and p <= 3
            for p in positions
        ),
        "top_1": sum(p == 1 for p in positions),
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = eval_dir / f"corpus_v2_eval_{timestamp}.json"

    with output_path.open("x", encoding="utf-8") as file:
        json.dump(
            {
                "collection": settings.qdrant_collection,
                "dataset": dataset_path.name,
                "summary": summary,
                "results": results,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\nИтого:", summary)
    print("Отчёт:", output_path)


if __name__ == "__main__":
    main()