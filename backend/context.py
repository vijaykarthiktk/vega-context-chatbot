"""Context window management.

Two real strategies, selectable with CONTEXT_STRATEGY:

- ``summarize`` (default): once the history no longer fits the token budget,
  the oldest messages are folded into a running summary by the model. The
  summary is prepended to the system prompt on every later turn, while the
  most recent messages are still sent verbatim. If summarisation itself
  fails, the request gracefully falls back to truncation.
- ``truncate``: simply drop the oldest messages until the history fits,
  always keeping the most recent exchange.

Token counts are estimated from characters (about 4 characters per token).
That is provider-agnostic and good enough for budgeting; exact counts would
require a provider round-trip on every message.
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from .conversations import Conversation
from .models import Message

CHARS_PER_TOKEN = 4
MESSAGE_OVERHEAD_TOKENS = 4

Summarizer = Callable[[str | None, Sequence[Message]], Awaitable[str]]


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def message_tokens(message: Message) -> int:
    return estimate_tokens(message.content) + MESSAGE_OVERHEAD_TOKENS


def messages_tokens(messages: Sequence[Message]) -> int:
    return sum(message_tokens(m) for m in messages)


def total_tokens(system: str, summary: str | None, messages: Sequence[Message]) -> int:
    return estimate_tokens(system) + estimate_tokens(summary or "") + messages_tokens(messages)


def compose_system(base: str, summary: str | None) -> str:
    if not summary:
        return base
    return (
        f"{base}\n\n"
        "# Running summary of earlier conversation\n"
        "The chat below the summary was compressed to fit the context window. "
        "Treat the summary as reliable memory of what was said earlier.\n\n"
        f"{summary}"
    )


def _cap(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "\u2026"


@dataclass
class ContextWindow:
    """Exactly what gets sent to the model for one turn."""

    system: str
    messages: list[Message]
    summary: str | None
    strategy: str  # "none" | "summarize" | "truncate"
    folded: int = 0
    dropped: int = 0


def _trim_to_budget(messages: list[Message], budget: int, keep_min: int = 2) -> list[Message]:
    kept = list(messages)
    while len(kept) > keep_min and messages_tokens(kept) > budget:
        kept.pop(0)
    return kept


async def build_context(
    conversation: Conversation,
    *,
    system_prompt: str,
    max_tokens: int,
    keep_recent: int,
    strategy: str,
    summary_max_chars: int,
    summarizer: Summarizer,
) -> ContextWindow:
    history = list(conversation.messages[conversation.summarized_count :])
    summary = conversation.summary

    if total_tokens(system_prompt, summary, history) <= max_tokens:
        return ContextWindow(
            system=compose_system(system_prompt, summary),
            messages=history,
            summary=summary,
            strategy="none",
        )

    folded = 0
    strategy_used = "truncate"

    if strategy == "summarize" and len(history) > keep_recent:
        # How many of the oldest messages must be folded so the rest fits?
        budget = max_tokens - estimate_tokens(system_prompt)
        running = estimate_tokens(summary or "") + messages_tokens(history)
        fold = 0
        while len(history) - fold > keep_recent and running > budget:
            running -= message_tokens(history[fold])
            fold += 1

        if fold:
            try:
                new_summary = await summarizer(summary, history[:fold])
            except Exception:
                new_summary = None  # fall back to truncation below

            if new_summary and new_summary.strip():
                summary = _cap(new_summary.strip(), summary_max_chars)
                conversation.summary = summary
                conversation.summarized_count += fold
                history = history[fold:]
                folded = fold
                strategy_used = "summarize"

    system = compose_system(system_prompt, summary)
    kept = _trim_to_budget(history, max_tokens - estimate_tokens(system))
    dropped = len(history) - len(kept)

    if strategy_used != "summarize":
        strategy_used = "truncate" if dropped else "none"

    return ContextWindow(
        system=system,
        messages=kept,
        summary=summary,
        strategy=strategy_used,
        folded=folded,
        dropped=dropped,
    )
