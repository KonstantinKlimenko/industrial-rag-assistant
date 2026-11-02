import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from docx import Document

from industrial_rag_assistant.rag.loaders import load_text_file, load_document


class TestLoaders(unittest.TestCase):
    def test_load_text_file_read_utf8_text(self) -> None:
        with TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "manual.txt"
            expected_text = "Перед входом нужно надеть защитную каску."
            file_path.write_text(expected_text, encoding="utf-8")

            text = load_text_file(file_path)

            self.assertEqual(text, expected_text)

    def test_load_document_reads_txt_file(self) -> None:
        with TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "manual.txt"
            expected_text = "О неисправности сообщить руководителю смены."
            file_path.write_text(expected_text, encoding="utf-8")

            text = load_document(file_path)

            self.assertEqual(text, expected_text)

    def test_load_document_rejects_unsupported_file_type(self) -> None:
        file_path = Path("manual.xlsx")

        with self.assertRaisesRegex(ValueError, "Unsupported file type"):
            load_document(file_path)

    def test_load_document_reads_docx_in_order(self) -> None:
        with TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "manual.docx"

            document = Document()
            document.add_paragraph("Средства защиты")

            table = document.add_table(rows=1, cols=2)
            table.cell(0, 0).text = "Каска"
            table.cell(0, 1).text = "Защита головы"

            document.add_paragraph("Перед работой осмотрите каску.")
            document.save(str(file_path))

            text = load_document(file_path)

            expected_text = (
                "Средства защиты\n\n"
                "Каска\tЗащита головы\n\n"
                "Перед работой осмотрите каску."
            )
            self.assertEqual(text, expected_text)

    def test_load_docx_does_not_duplicate_merged_cells(self) -> None:
        with TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "merged.docx"

            document = Document()
            table = document.add_table(rows=2, cols=2)

            merged_cell = table.cell(0, 0).merge(table.cell(0, 1))
            merged_cell.text = "Общее примечание"

            table.cell(1, 0).text = "50"
            table.cell(1, 1).text = "50"

            document.save(str(file_path))

            text = load_document(file_path)

            self.assertEqual(
                text,
                "Общее примечание\n\n50\t50",
            )

if __name__ == "__main__":
    unittest.main()
