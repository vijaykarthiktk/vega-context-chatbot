"""OpenAI provider (official openai SDK)."""

from __future__ import annotations

import asyncio
import logging

from openai import AsyncOpenAI

from ..models import Message
from .base import LLMError, friendly_error

logger = logging.getLogger(__name__)


class OpenAIProvider:
    name = "OpenAI"

    def __init__(self, api_key: str | None, model: str, timeout: float = 45.0) -> None:
        if not api_key:
            raise LLMError(
                "No OpenAI API key configured. Set OPENAI_API_KEY in your .env file."
            )
        self._client = AsyncOpenAI(api_key=api_key, timeout=timeout, max_retries=0)
        self._model = model
        self._timeout = timeout

    async def complete(self, system: str, messages: list[Message]) -> str:
        payload = [{"role": "system", "content": system}]
        payload += [{"role": m.role.value, "content": m.content} for m in messages]

        try:
            async with asyncio.timeout(self._timeout):
                response = await self._client.chat.completions.create(
                    model=self._model,
                    messages=payload,
                )
        except TimeoutError:
            raise LLMError(
                "The model took too long to respond. Please try again.",
                retryable=True,
            ) from None
        except Exception as exc:
            logger.warning("OpenAI request failed: %s", exc)
            raise friendly_error(exc, provider="OpenAI", key_env="OPENAI_API_KEY") from exc

        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise LLMError(
                "The model returned an empty response. Please try again.",
                retryable=True,
            )
        return text
