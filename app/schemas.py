"""Pydantic request/response models matching API_CONTRACT.md exactly."""

from typing import List

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class Citation(BaseModel):
    doc_id: str
    section: str
    quote: str


class AskResponse(BaseModel):
    question: str
    answered: bool
    answer: str
    citations: List[Citation]


class ErrorResponse(BaseModel):
    error: str
