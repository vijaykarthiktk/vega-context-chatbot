"""Tests for the context window manager."""

from __future__ import annotations

import asyncio

from backend.context import build_context, estimate_tokens
from backend.conversations import Conversation
from backend.models import Role

SYSTEM = "You are a test bot."


def make_conversation(turns: int = 6, length: int = 100) -> Conversation:
    conversation = Conversation()
    for i in range(turns):
        conversation.append(Role.user, f"user message {i} " + "x" * length)
        conversation.append(Role.assistant, f"assistant message {i} " + "y" * length)
    return conversation


async def record_summarizer(calls):
    async def summarize(previous, messages):
        calls.append((previous, list(messages)))
        return f"summary of {len(messages)} messages"

    return summarize


async def failing_summarizer(previous, messages):
    raise RuntimeError("summarizer is down")


def run(conversation, **overrides):
    options = {
        "system_prompt": SYSTEM,
        "max_tokens": 10_000,
        "keep_recent": 4,
        "strategy": "summarize",
        "summary_max_chars": 500,
        "summarizer": failing_summarizer,
    }
    options.update(overrides)
    return asyncio.run(build_context(conversation, **options))


def test_estimate_tokens_is_character_based():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_under_budget_sends_everything_untouched():
    conversation = make_conversation(turns=2, length=10)
    context = run(conversation)

    assert context.strategy == "none"
    assert context.messages == conversation.messages
    assert context.summary is None
    assert context.folded == 0


def test_truncate_drops_oldest_messages_and_keeps_recent_ones():
    conversation = make_conversation(turns=6)
    context = run(conversation, strategy="truncate", max_tokens=120)

    assert context.strategy == "truncate"
    assert 2 <= len(context.messages) < len(conversation.messages)
    assert context.messages[-1] == conversation.messages[-1]
    assert conversation.summary is None


def test_summarize_folds_old_messages_and_updates_the_conversation():
    conversation = make_conversation(turns=6)
    calls = []

    async def summarize(previous, messages):
        calls.append((previous, list(messages)))
        return f"summary of {len(messages)} messages"

    context = asyncio.run(
        build_context(
            conversation,
            system_prompt=SYSTEM,
            max_tokens=120,
            keep_recent=4,
            strategy="summarize",
            summary_max_chars=500,
            summarizer=summarize,
        )
    )

    assert context.strategy == "summarize"
    assert context.folded > 0
    assert conversation.summarized_count == context.folded
    assert conversation.summary == f"summary of {context.folded} messages"
    assert calls and calls[0][0] is None
    # The summary is injected into the system prompt.
    assert conversation.summary in context.system
    # Recently kept messages are the tail of the transcript.
    assert context.messages == conversation.messages[conversation.summarized_count :][-len(context.messages) :]


def test_summary_is_reused_and_old_messages_are_not_summarised_twice():
    conversation = make_conversation(turns=6)
    calls = []

    async def summarize(previous, messages):
        calls.append((previous, list(messages)))
        return "a running summary"

    asyncio.run(
        build_context(
            conversation,
            system_prompt=SYSTEM,
            max_tokens=120,
            keep_recent=4,
            strategy="summarize",
            summary_max_chars=500,
            summarizer=summarize,
        )
    )
    calls.clear()

    context = run(conversation, max_tokens=10_000)

    assert calls == []
    assert context.strategy == "none"
    assert "a running summary" in context.system
    assert context.messages == conversation.messages[conversation.summarized_count :]


def test_summarizer_failure_falls_back_to_truncation():
    conversation = make_conversation(turns=6)
    context = run(conversation, max_tokens=120, keep_recent=4)

    assert context.strategy == "truncate"
    assert context.summary is None
    assert conversation.summary is None
    assert conversation.summarized_count == 0
    assert context.messages[-1] == conversation.messages[-1]


def test_summary_is_capped_to_the_configured_length():
    conversation = make_conversation(turns=6)

    async def verbose_summarizer(previous, messages):
        return "z" * 5000

    asyncio.run(
        build_context(
            conversation,
            system_prompt=SYSTEM,
            max_tokens=120,
            keep_recent=4,
            strategy="summarize",
            summary_max_chars=300,
            summarizer=verbose_summarizer,
        )
    )

    assert conversation.summary is not None
    assert len(conversation.summary) <= 300


def test_huge_recent_messages_are_trimmed_after_summarising():
    conversation = Conversation()
    conversation.append(Role.user, "old " * 50)
    conversation.append(Role.assistant, "reply " * 50)
    conversation.append(Role.user, "huge " * 2000)
    conversation.append(Role.assistant, "huge reply " * 2000)
    conversation.append(Role.user, "last question")

    async def summarize(previous, messages):
        return "short summary"

    context = asyncio.run(
        build_context(
            conversation,
            system_prompt=SYSTEM,
            max_tokens=300,
            keep_recent=4,
            strategy="summarize",
            summary_max_chars=200,
            summarizer=summarize,
        )
    )

    assert context.strategy == "summarize"
    assert context.messages[-1].content == "last question"
    assert context.dropped > 0
