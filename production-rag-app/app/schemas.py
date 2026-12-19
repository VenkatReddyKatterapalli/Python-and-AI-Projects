"""Typed API request/response contracts."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=10)
    document_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str):
        value = value.strip()
        if len(value) < 3:
            raise ValueError("question must contain at least 3 characters")
        return value


class IngestResult(BaseModel):
    document_id: str
    filename: str
    chunks_indexed: int
    elapsed_ms: float


class Evidence(BaseModel):
    citation: str
    document_id: str
    filename: str
    page: int | None = None
    chunk: int
    score: float
    text: str


class AnswerDraft(BaseModel):
    """LLM output is constrained to this schema."""
    answer: str = Field(description="Answer using only the provided evidence, or a refusal")
    citation_ids: list[str] = Field(description="IDs of evidence passages supporting the answer")
    can_answer: bool = Field(description="False when the evidence does not answer the question")


class AnswerResult(BaseModel):
    status: Literal["answered", "insufficient_context"]
    answer: str
    sources: list[Evidence]
    retrieved_contexts: list[str]
    latency_ms: float


class DeleteResult(BaseModel):
    document_id: str
    deleted_chunks: int
