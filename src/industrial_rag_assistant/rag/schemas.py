from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    text: str
    source: str
    chunk_index: int = Field(ge=0)


class ScoredChunk(BaseModel):
    chunk: DocumentChunk
    score: float
