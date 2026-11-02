from pydantic import BaseModel, Field
from typing import Literal


class DocumentChunk(BaseModel):
    text: str
    source: str
    chunk_index: int = Field(ge=0)


class ScoredChunk(BaseModel):
    chunk: DocumentChunk
    score: float

class DocumentPage(BaseModel):
    text: str
    source: str
    page_number: int = Field(ge=1)
    extraction_method: Literal["pdf_text"] = "pdf_text"
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)