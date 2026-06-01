from pydantic import BaseModel, Field
from typing import List, Optional


class Message(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    history: List[Message] = []
    use_retrieval: bool = True
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: int = Field(default=50, ge=1, le=200)
    max_new_tokens: int = Field(default=256, ge=1, le=2048)


class ChatResponse(BaseModel):
    response: str
    retrieved_context: Optional[List[str]] = None
