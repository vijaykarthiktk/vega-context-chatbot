# Vega - a context-aware chatbot

A complete little chatbot: a FastAPI backend that talks to a real LLM API, a
vanilla-JS chat frontend, per-conversation memory, and genuine context window
management so long conversations keep working instead of falling off a cliff.

![stack](https://img.shields.io/badge/stack-FastAPI%20%C2%B7%20vanilla%20JS-4fd1c5?style=flat-square)

## Features

- **Real LLM backend** - `POST /api/chat` sends the user message plus the
  conversation context to Gemini (default) or OpenAI and returns the reply.
- **Multi-turn memory** - each conversation keeps its own history, so the
  model can reference something said several messages earlier.
- **Context window management** - when the history outgrows the budget, older
  messages are folded into a running summary (default), or trimmed
  (`CONTEXT_STRATEGY=truncate`). The recent messages are always sent verbatim.
- **Defined persona** - Vega has a system prompt with a role, tone and rules.
- **Real error handling** - missing key, rate limits, timeouts, network
  failures and provider outages all produce clear, retryable messages in the
  UI instead of a broken screen.
- **Secrets stay out of git** - keys come from environment variables; `.env`
  is gitignored from the first commit.
- **Tested** - 24 tests cover the context manager, conversation store and API
  (with a fake provider, so they need no API key or network).

## Architecture

```
Browser (frontend/)
   │  POST /api/chat { conversation_id?, message }
   ▼
FastAPI (backend/app.py)
   │  ConversationStore ── per-conversation history + lock
   ▼
Context manager (backend/context.py)
   │  fits history into the token budget:
   │  fold oldest messages into a running summary, keep recent ones raw
   ▼
LLM provider (backend/llm/)
   │  Gemini (default) or OpenAI, behind one interface
   ▼
LLM API  ──►  reply  ──►  appended to history  ──►  returned to the browser
```

## Quickstart

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# put your key in .env: GEMINI_API_KEY=... (or OPENAI_API_KEY=... and LLM_PROVIDER=openai)

uvicorn backend.app:app --reload
```

Open http://127.0.0.1:8000.

Get a free Gemini key at [Google AI Studio](https://aistudio.google.com/apikey)
or an OpenAI key at [platform.openai.com](https://platform.openai.com/api-keys).

## Configuration

All settings are optional except the API key for your chosen provider.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | `gemini` | `gemini` or `openai` |
| `GEMINI_API_KEY` | - | Key for Gemini |
| `OPENAI_API_KEY` | - | Key for OpenAI |
| `LLM_MODEL` | provider default | e.g. `gemini-2.5-flash`, `gpt-4o-mini` |
| `CONTEXT_STRATEGY` | `summarize` | `summarize` or `truncate` |
| `MAX_CONTEXT_TOKENS` | `6000` | Token budget sent to the model |
| `RECENT_MESSAGES_KEPT` | `8` | Messages always kept verbatim |
| `SUMMARY_MAX_CHARS` | `3000` | Hard cap on the running summary |
| `REQUEST_TIMEOUT_SECONDS` | `45` | Timeout around each model call |

## How context management works

The full transcript is kept for the UI, but the model only receives what fits
the budget (`MAX_CONTEXT_TOKENS`, estimated at ~4 characters per token):

1. If the conversation fits, it is sent as-is.
2. If not, and the strategy is `summarize`, the oldest messages beyond
   `RECENT_MESSAGES_KEPT` are folded into a running summary by the model. The
   summary lives in the system prompt from then on, and already-summarized
   messages are never summarized twice.
3. If summarization fails (or the strategy is `truncate`), the oldest
   messages are simply dropped, always keeping the latest exchange.
4. Even after summarizing, oversized recent messages are trimmed to fit.

The API response includes what happened per turn:

```json
{ "context": { "strategy": "summarize", "messages_in_context": 8,
               "messages_folded": 6, "summary_active": true } }
```

The UI shows a small note in the thread when compression happens, so you can
see the strategy working during a long conversation.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/chat` | Send `{ message, conversation_id? }`, get `{ conversation_id, reply, context }` |
| `POST` | `/api/conversations` | Create an empty conversation |
| `GET` | `/api/conversations/{id}` | Full transcript + running summary |
| `DELETE` | `/api/conversations/{id}` | Forget a conversation |
| `GET` | `/api/health` | Provider, model, key status, context settings |

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

No API key needed: the API tests use a fake provider.

## Project layout

```
backend/
  app.py            FastAPI routes, error mapping, static frontend
  config.py         environment-driven settings
  context.py        context window strategies (summarize / truncate)
  conversations.py  per-conversation state + bounded in-memory store
  models.py         shared message type and API schemas
  prompts.py        Vega's persona and the summarisation prompt
  llm/
    base.py         provider protocol, LLMError, friendly error mapping
    gemini.py       Gemini provider
    openai_provider.py  OpenAI provider
frontend/
  index.html, styles.css, app.js
tests/
  test_context.py, test_conversations.py, test_api.py
```

## Design notes and trade-offs

- **In-memory storage.** Conversations are lost on restart and capped at 500
  (LRU eviction). `ConversationStore` is the only piece that would need to
  change for Redis or a database.
- **Estimated tokens.** Counting exact tokens would mean a provider call per
  message; a character-based estimate is provider-agnostic and conservative
  enough for budgeting.
- **Non-streaming replies.** Simpler and easier to error-handle; streaming
  would be the next UX upgrade.
- **One process, no auth.** It is a local dev app; deployment would need a
  shared store, authentication and rate limiting.

## What I'd add next

Streaming responses, a conversation sidebar, Redis persistence, request
rate limiting, and per-user auth.
