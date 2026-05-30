from pathlib import Path

from industrial_rag_assistant.rag.ingestion import ingest_text_file
from industrial_rag_assistant.rag.vector_store import upsert_chunks


def main() -> None:
    chunks = ingest_text_file(
        file_path=Path("data/raw/safety_demo.txt"),
        chunk_size=250,
        chunk_overlap=50,
    )

    upsert_chunks(chunks)

    print(f"Indexed chunks: {len(chunks)}")


if __name__ == "__main__":
    main()
