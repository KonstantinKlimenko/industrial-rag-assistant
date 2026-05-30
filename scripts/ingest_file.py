import argparse
from pathlib import Path

from industrial_rag_assistant.rag.ingestion import ingest_document
from industrial_rag_assistant.rag.vector_store import upsert_chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Index a document into Qdrant.")
    parser.add_argument("file_path", type=Path)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=80)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    chunks = ingest_document(
        file_path=args.file_path,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    upsert_chunks(chunks)

    print(f"Indexed file: {args.file_path}")
    print(f"Indexed chunks: {len(chunks)}")


if __name__ == "__main__":
    main()
