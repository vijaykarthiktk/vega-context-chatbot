"""Provider-agnostic LLM interface and shared error handling."""

from __future__ import annotations

from typing import Protocol

from ..models import Message


class LLMError(Exception):
    """An error whose message is safe and useful to show to the end user."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class LLMProvider(Protocol):
    name: str

    async def complete(self, system: str, messages: list[Message]) -> str:
        """Return the assistant's reply for the given context."""
        ...


def friendly_error(exc: Exception, *, provider: str, key_env: str) -> LLMError:
    """Map a provider/network exception to a user-safe message.

    The original exception is logged by the caller; its text is never shown
    to the user, so API keys or internals cannot leak into the UI.
    """
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    text = str(exc).lower()

    if code == 429 or "rate limit" in text or "quota" in text:
        return LLMError(
            "The model is rate limited right now. Wait a moment and try again.",
            retryable=True,
        )
    if code in (401, 403) or "api key" in text or "permission" in text or "unauthenticated" in text:
        return LLMError(
            f"The {provider} API rejected the credentials. "
            f"Check {key_env} in your .env file."
        )
    if "connect" in text or "network" in text or "dns" in text or "timeout" in text:
        return LLMError(
            "Could not reach the model provider. Check your internet connection and try again.",
            retryable=True,
        )
    if isinstance(code, int) and code >= 500:
        return LLMError(
            f"The {provider} API had a server error. Please try again.",
            retryable=True,
        )
    return LLMError(
        f"The {provider} request failed. Please try again.",
        retryable=True,
    )
