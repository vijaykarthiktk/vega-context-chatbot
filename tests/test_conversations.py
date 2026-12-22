"""Tests for the conversation model and store."""

from __future__ import annotations

from backend.conversations import Conversation, ConversationStore
from backend.models import Role


def test_conversation_records_and_pops_messages():
    conversation = Conversation()
    conversation.append(Role.user, "hello")
    conversation.append(Role.assistant, "hi there")

    assert [m.content for m in conversation.messages] == ["hello", "hi there"]
    assert conversation.pop_last().content == "hi there"
    assert conversation.pop_last().content == "hello"
    assert conversation.pop_last() is None


def test_store_create_get_delete():
    store = ConversationStore()
    conversation = store.create()

    assert store.get(conversation.id) is conversation
    assert store.get("missing") is None
    assert store.delete(conversation.id) is True
    assert store.delete(conversation.id) is False
    assert len(store) == 0


def test_store_evicts_least_recently_used_conversations():
    store = ConversationStore(max_conversations=2)
    first = store.create()
    second = store.create()
    store.get(first.id)  # touch first so second is now the oldest
    third = store.create()

    assert store.get(first.id) is first
    assert store.get(second.id) is None
    assert store.get(third.id) is third
    assert len(store) == 2
