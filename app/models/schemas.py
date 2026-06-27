from pydantic import BaseModel
from typing import Any


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "llama3.2"
    messages: list[ChatMessage]
    namespace: str = "default"


class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    model: str
    choices: list[dict[str, Any]]
    cache_hit: bool = False
    similarity: float | None = None
