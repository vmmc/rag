# backend/app/api/schemas.py

from pydantic import BaseModel
from typing import List


class IngestRequest(BaseModel):
    text: str


class ChatRequest(BaseModel):
    query: str

class RetrievedChunk(BaseModel):
    text: str
    score: float

class ChatResponse(BaseModel):
    answer: str
    retrieved_chunks: List[RetrievedChunk]