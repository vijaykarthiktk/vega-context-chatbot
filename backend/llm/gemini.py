"""Google Gemini provider (google-genai SDK)."""

from __future__ import annotations

import asyncio
import logging

from google import genai
from google.genai import types

from ..models import Message, Role
from .base import LLMError, friendly_error

logger = logging.getLogger(__name__)


class GeminiProvider:
    name = "Gemini"

    def __init__(self, api_key: str | None, model: str, timeout: float = 45.0) -> None:
        if not api_key:
            raise LLMError(
                "No Gemini API key configured. Set GEMINI_API_KEY in your .env file."
            )
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._timeout = timeout

    async def complete(self, system: str, messages: list[Message]) -> str:
        contents = [
            types.Content(
                role="user" if m.role == Role.user else "model",
                parts=[types.Part(text=m.content)],
            )
            for m in messages
        ]
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.8,
            max_output_tokens=2048,
        )

        try:
            async with asyncio.timeout(self._timeout):
                response = await self._client.aio.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
        except TimeoutError:
            raise LLMError(
                "The model took too long to respond. Please try again.",
                retryable=True,
            ) from None
        except Exception as exc:
            logger.warning("Gemini request failed: %s", exc)
            raise friendly_error(exc, provider="Gemini", key_env="GEMINI_API_KEY") from exc

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise LLMError(
                "The model returned an empty response. Please try again.",
                retryable=True,
            )
        return text
