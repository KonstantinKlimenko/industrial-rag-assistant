from pydantic import BaseModel


class RootResponse(BaseModel):
    message: str
    docs: str


class HealthResponse(BaseModel):
    status: str
    app: str
    environment: str


class VersionResponse(BaseModel):
    version: str
    stage: str


class ChunkResponse(BaseModel):
    text: str
    source: str
    chunk_index: int


class SearchRequest(BaseModel):
    query: str
    limit: int = 3
    score_threshold: float | None = None
    keyword_boost: float = 0.0


class AskRequest(BaseModel):
    query: str
    limit: int = 3
    score_threshold: float | None = None
    keyword_boost: float = 0.0


class ScoredChunkResponse(BaseModel):
    text: str
    source: str
    chunk_index: int
    score: float


class IngestResponse(BaseModel):
    indexed_chunks: int
    collection: str


class DocumentIngestRequest(BaseModel):
    file_path: str
    chunk_size: int = 500
    chunk_overlap: int = 80


class SourceResponse(BaseModel):
    text: str
    source: str
    chunk_index: int
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
