import unittest
from pathlib import Path

from industrial_rag_assistant.rag.loaders import load_text_file, load_document


class TestLoaders(unittest.TestCase):
    def test_load_text_file_read_utf8_text(self) -> None:
        file_path = Path("data/raw/safety_demo.txt")

        text = load_text_file(file_path)

        self.assertIn("защитную каску", text)
        self.assertIn("руководителю смены", text)

    def test_load_document_reads_txt_file(self) -> None:
        file_path = Path("data/raw/safety_demo.txt")

        text = load_document(file_path)

        self.assertIn("защитную каску", text)

    def test_load_document_rejects_unsupported_file_type(self) -> None:
        file_path = Path("data/raw/manual.docx")

        with self.assertRaisesRegex(ValueError, "Unsupported file type"):
            load_document(file_path)


if __name__ == "__main__":
    unittest.main()
