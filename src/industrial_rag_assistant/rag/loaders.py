from pathlib import Path
from pypdf import PdfReader
from docx import Document
from docx.text.paragraph import Paragraph
from industrial_rag_assistant.rag.schemas import DocumentPage


def load_text_file(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8")

def load_pdf_pages(file_path: Path) -> list[DocumentPage]:
    reader = PdfReader(file_path)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        reasons = []

        if not text.strip():
            reasons.append("no_text")
        elif len(text.strip()) < 100:
            reasons.append("low_text")

        pages.append(DocumentPage(
            text=text,
            source=file_path.name,
            page_number=page_number,
            needs_review=bool(reasons),
            review_reasons=reasons,
        ))

    return pages

def load_pdf_file(file_path: Path) -> str:
    return "\n\n".join(
        page.text
        for page in load_pdf_pages(file_path)
        if page.text.strip()
    )

def row_to_text(row):
    texts = []
    cells = row.cells
    position = 0

    while position < len(cells):
        cell = cells[position]
        texts.append(cell.text.strip())

        position += cell.grid_span

    return "\t".join(texts)

def load_docx_file(file_path: Path) -> str:
    document = Document(str(file_path))
    text_blocks: list[str] = []

    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            if block.text.strip():
                text_blocks.append(block.text)
        else:
            for row in block.rows:
                row_text = row_to_text(row)
                if row_text.strip():
                    text_blocks.append(row_text)

    return "\n\n".join(text_blocks)


def load_document(file_path: Path) -> str:
    suffix = file_path.suffix.lower()

    if suffix == ".txt":
        return load_text_file(file_path)
    if suffix == ".pdf":
        return load_pdf_file(file_path)
    if suffix == ".docx":
        return load_docx_file(file_path)

    raise ValueError(f"Unsupported file type: {suffix}")
