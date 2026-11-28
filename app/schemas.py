from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RequestModel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)


class SearchRequest(RequestModel):
    document_id: str = Field(min_length=8, max_length=64)
    query: str = Field(min_length=2, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class AskRequest(RequestModel):
    document_id: str = Field(min_length=8, max_length=64)
    question: str = Field(min_length=3, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class DocumentMetadata(BaseModel):
    id: str
    filename: str
    content_type: str
    content_hash: str
    created_at: datetime
    page_count: int
    chunk_count: int
    splitter: Literal["recursive_character", "token"]
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    embedding_dimensions: int


class ChunkRecord(BaseModel):
    id: str
    document_id: str
    text: str
    source: str
    page: int | None = None
    chunk_index: int
    splitter: str


class SearchMatch(BaseModel):
    chunk: ChunkRecord
    score: float


class Citation(BaseModel):
    number: int
    source: str
    page: int | None = None
    chunk_id: str
    excerpt: str
    score: float


class DocumentListResponse(BaseModel):
    documents: list[DocumentMetadata]


class SearchResponse(BaseModel):
    document_id: str
    query: str
    matches: list[SearchMatch]


class AskResponse(BaseModel):
    document_id: str
    question: str
    answer: str
    citations: list[Citation]
    matches: list[SearchMatch]
    model: str
    mode: Literal["demo", "openai", "groq"]
    had_context: bool


class HealthResponse(BaseModel):
    status: Literal["ok"]
    mode: Literal["demo", "openai", "groq"]
    embedding_model: str
    answer_model: str
    indexed_documents: int


class ErrorResponse(BaseModel):
    detail: str
