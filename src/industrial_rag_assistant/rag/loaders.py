from pathlib import Path
from pypdf import PdfReader


def load_text_file(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8")


def load_pdf_file(file_path: Path) -> str:
    reader = PdfReader(file_path)

    pages_text = []

    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages_text.append(text)

    return "\n\n".join(pages_text)


def load_document(file_path: Path) -> str:
    suffix = file_path.suffix.lower()

    if suffix == ".txt":
        return load_text_file(file_path)
    if suffix == ".pdf":
        return load_pdf_file(file_path)

    raise ValueError(f"Unsupported file type: {suffix}")
