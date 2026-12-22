"""FastAPI application: chat API + the static frontend."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings, load_settings
from .context import build_context
from .conversations import ConversationStore
from .llm import LLMError, LLMProvider, build_provider
from .models import (
    ChatRequest,
    ChatResponse,
    ContextInfo,
    ConversationOut,
    Message,
    Role,
)
from .prompts import SYSTEM_PROMPT, SUMMARY_SYSTEM_PROMPT, build_summary_prompt

logger = logging.getLogger("vega")

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def create_app(
    settings: Settings | None = None,
    provider: LLMProvider | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    store = ConversationStore()
    app = FastAPI(title="Vega Chat", version="1.0.0")
    app.state.settings = settings
    app.state.store = store
    app.state.provider = provider

    if provider is None and settings.api_key is None:
        logger.warning(
            "No API key found for provider %r. Set it in .env before chatting.",
            settings.provider,
        )

    def get_provider() -> LLMProvider:
        # Built lazily so the app (and its UI) can start without a key.
        if app.state.provider is None:
            app.state.provider = build_provider(settings)
        return app.state.provider

    async def summarize(previous: str | None, messages: Sequence[Message]) -> str:
        prompt = build_summary_prompt(previous, messages, settings.summary_max_chars)
        return await get_provider().complete(
            SUMMARY_SYSTEM_PROMPT,
            [Message(Role.user, prompt)],
        )

    # ------------------------------------------------------------------ API

    @app.get("/api/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "provider": settings.provider,
            "model": settings.model,
            "api_key_configured": bool(settings.api_key) or app.state.provider is not None,
            "context_strategy": settings.context_strategy,
            "max_context_tokens": settings.max_context_tokens,
        }

    @app.post("/api/conversations", response_model=ConversationOut)
    async def create_conversation() -> dict:
        return store.create().to_dict()

    @app.get("/api/conversations/{conversation_id}", response_model=ConversationOut)
    async def get_conversation(conversation_id: str) -> dict:
        conversation = store.get(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return conversation.to_dict()

    @app.delete("/api/conversations/{conversation_id}")
    async def delete_conversation(conversation_id: str) -> dict:
        if not store.delete(conversation_id):
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return {"deleted": True}

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(request: ChatRequest) -> ChatResponse:
        if request.conversation_id:
            conversation = store.get(request.conversation_id)
            if conversation is None:
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found. It may have expired - start a new chat.",
                )
        else:
            conversation = store.create()

        async with conversation.lock:
            conversation.append(Role.user, request.message)
            try:
                active_provider = get_provider()
                context = await build_context(
                    conversation,
                    system_prompt=SYSTEM_PROMPT,
                    max_tokens=settings.max_context_tokens,
                    keep_recent=settings.recent_messages_kept,
                    strategy=settings.context_strategy,
                    summary_max_chars=settings.summary_max_chars,
                    summarizer=summarize,
                )
                reply = await active_provider.complete(context.system, context.messages)
            except LLMError as exc:
                conversation.pop_last()
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            except Exception:
                conversation.pop_last()
                logger.exception("Unexpected error while handling a chat turn")
                raise HTTPException(
                    status_code=500,
                    detail="Something went wrong while talking to the model. Please try again.",
                ) from None

            conversation.append(Role.assistant, reply)

        return ChatResponse(
            conversation_id=conversation.id,
            reply=reply,
            context=ContextInfo(
                strategy=context.strategy,
                messages_in_context=len(context.messages),
                messages_folded=context.folded,
                summary_active=bool(context.summary),
            ),
        )

    # ------------------------------------------------------------- Frontend

    if FRONTEND_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        index_file = FRONTEND_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Frontend not found.")
        return FileResponse(index_file)

    return app


app = create_app()
