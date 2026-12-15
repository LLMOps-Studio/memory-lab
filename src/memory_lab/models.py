"""Request and response models of the memory-lab API."""

from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str
    message: str
    history: list[dict[str, str]] = []
    # A model name of the gateway; default OLLAMA_DEFAULT_MODEL.
    model: str | None = None


class ChatResponse(BaseModel):
    status: Literal["success"] = "success"
    response: str
    session_id: str
    # The fact saved to long-term memory this turn, or None.
    saved_fact: str | None = None
    recalled_facts: list[str] = []


class FeedbackRequest(BaseModel):
    session_id: str
    user_message: str
    ai_response: str
    rating: Literal[1, -1] = Field(description="1: accurate, -1: wrong or forgotten.")


class FeedbackRecord(BaseModel):
    id: str
    session_id: str
    rating: int


class ConsistencyRequest(BaseModel):
    model: str | None = None
