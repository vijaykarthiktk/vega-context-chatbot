"""Per-conversation state and a bounded in-memory store for it."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import OrderedDict

from .models import Message, Role


class Conversation:
    """One chat thread.

    ``messages`` always holds the full transcript (what the UI shows).
    ``summary`` + ``summarized_count`` describe how much of the *prefix* of
    that transcript has been compressed into a running summary for the model.
    """

    def __init__(self, conversation_id: str | None = None) -> None:
        self.id = conversation_id or uuid.uuid4().hex
        self.messages: list[Message] = []
        self.summary: str | None = None
        self.summarized_count = 0
        self.created_at = time.time()
        self.updated_at = self.created_at
        self.lock = asyncio.Lock()

    def append(self, role: Role, content: str) -> Message:
        message = Message(role=role, content=content)
        self.messages.append(message)
        self.updated_at = time.time()
        return message

    def pop_last(self) -> Message | None:
        if not self.messages:
            return None
        self.updated_at = time.time()
        return self.messages.pop()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "messages": [m.as_dict() for m in self.messages],
            "summary": self.summary,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class ConversationStore:
    """Bounded in-memory conversation store.

    Least-recently-used conversations are evicted once the cap is reached.
    A production deployment would swap this for Redis or a database; the
    rest of the app only depends on this small interface.
    """

    def __init__(self, max_conversations: int = 500) -> None:
        self._items: OrderedDict[str, Conversation] = OrderedDict()
        self._max = max_conversations

    def create(self, conversation_id: str | None = None) -> Conversation:
        conversation = Conversation(conversation_id)
        self._items[conversation.id] = conversation
        while len(self._items) > self._max:
            self._items.popitem(last=False)
        return conversation

    def get(self, conversation_id: str) -> Conversation | None:
        conversation = self._items.get(conversation_id)
        if conversation is not None:
            self._items.move_to_end(conversation_id)
        return conversation

    def delete(self, conversation_id: str) -> bool:
        return self._items.pop(conversation_id, None) is not None

    def __len__(self) -> int:
        return len(self._items)
