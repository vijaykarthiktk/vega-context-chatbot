"""Data models shared between the conversation, context and API layers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel, Field, field_validator

MAX_MESSAGE_CHARS = 8000


class Role(str, Enum):
    user = "user"
    assistant = "assistant"


@dataclass
class Message:
    role: Role
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role.value, "content": self.content}


# ---------------------------------------------------------------------------
# API schemas
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    conversation_id: str | None = Field(default=None, max_length=64)
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)

    @field_validator("message")
    @classmethod
    def _message_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message must not be blank")
        return value


class ContextInfo(BaseModel):
    """What the context manager did for this turn."""

    strategy: str  # "none" | "summarize" | "truncate"
    messages_in_context: int
    messages_folded: int
    summary_active: bool


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
    context: ContextInfo


class MessageOut(BaseModel):
    role: Role
    content: str


class ConversationOut(BaseModel):
    id: str
    messages: list[MessageOut]
    summary: str | None
    created_at: float
    updated_at: float
