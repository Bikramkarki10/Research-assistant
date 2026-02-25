from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    session_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceItem(BaseModel):
    id: int
    source: str
    chunk: str
    distance: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    session_id: str


class IngestResponse(BaseModel):
    added_chunks: int
    files: list[str]
