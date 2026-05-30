import unittest
from pathlib import Path

from industrial_rag_assistant.rag.ingestion import (
    ingest_text_file,
    normalize_source_path,
)


class TestIngestion(unittest.TestCase):
    def test_ingest_text_file_returns_document_chunks(self) -> None:
        file_path = Path("data/raw/safety_demo.txt")

        chunks = ingest_text_file(file_path=file_path, chunk_size=120, chunk_overlap=20)

        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].source, normalize_source_path(file_path))
        self.assertIn("промышленную площадку", chunks[0].text)

    def test_normalize_source_path_uses_posix_separators(self) -> None:
        source = normalize_source_path(Path("data/raw/safety_demo.txt"))

        self.assertEqual(source, "data/raw/safety_demo.txt")


if __name__ == "__main__":
    unittest.main()
