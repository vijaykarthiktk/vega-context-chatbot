"""LLM provider factory."""

from __future__ import annotations

from ..config import Settings
from .base import LLMError, LLMProvider


def build_provider(settings: Settings) -> LLMProvider:
    if settings.provider == "openai":
        from .openai_provider import OpenAIProvider

        return OpenAIProvider(settings.openai_api_key, settings.model, settings.request_timeout)

    from .gemini import GeminiProvider

    return GeminiProvider(settings.gemini_api_key, settings.model, settings.request_timeout)


__all__ = ["LLMError", "LLMProvider", "build_provider"]
