import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from industrial_rag_assistant.rag.ingestion import (
    ingest_text_file,
    normalize_source_path,
)


class TestIngestion(unittest.TestCase):
    def test_ingest_text_file_returns_document_chunks(self) -> None:
        with TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "manual.txt"
            text = (
                "Перед входом на промышленную площадку нужно надеть "
                "защитную каску. О неисправности оборудования необходимо "
                "сообщить руководителю смены."
            )
            file_path.write_text(text, encoding="utf-8")

            chunks = ingest_text_file(
                file_path=file_path,
                chunk_size=60,
                chunk_overlap=10,
            )

            self.assertGreater(len(chunks), 1)
            self.assertTrue(
                all(
                    chunk.source == normalize_source_path(file_path)
                    for chunk in chunks
                )
            )
            self.assertIn("промышленную площадку", chunks[0].text)
            self.assertTrue(chunks[-1].text.endswith("смены."))

    def test_normalize_source_path_uses_posix_separators(self) -> None:
        source = normalize_source_path(Path("data/raw/safety_demo.txt"))

        self.assertEqual(source, "data/raw/safety_demo.txt")


if __name__ == "__main__":
    unittest.main()
