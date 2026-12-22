"""Application settings, loaded from environment variables (and .env)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
}
VALID_PROVIDERS = tuple(DEFAULT_MODELS)
VALID_STRATEGIES = ("summarize", "truncate")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, ""))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, ""))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    provider: str = "gemini"
    model: str = DEFAULT_MODELS["gemini"]
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    context_strategy: str = "summarize"
    max_context_tokens: int = 6000
    recent_messages_kept: int = 8
    summary_max_chars: int = 3000
    request_timeout: float = 45.0

    @property
    def api_key(self) -> str | None:
        return self.gemini_api_key if self.provider == "gemini" else self.openai_api_key


def load_settings() -> Settings:
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider not in VALID_PROVIDERS:
        provider = "gemini"

    strategy = os.getenv("CONTEXT_STRATEGY", "summarize").strip().lower()
    if strategy not in VALID_STRATEGIES:
        strategy = "summarize"

    return Settings(
        provider=provider,
        model=os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODELS[provider],
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        context_strategy=strategy,
        max_context_tokens=max(500, _env_int("MAX_CONTEXT_TOKENS", 6000)),
        recent_messages_kept=max(2, _env_int("RECENT_MESSAGES_KEPT", 8)),
        summary_max_chars=max(200, _env_int("SUMMARY_MAX_CHARS", 3000)),
        request_timeout=max(5.0, _env_float("REQUEST_TIMEOUT_SECONDS", 45.0)),
    )
