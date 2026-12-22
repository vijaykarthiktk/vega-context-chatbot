"""End-to-end API tests using a fake LLM provider (no network, no API key)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import Settings
from backend.llm.base import LLMError
from backend.prompts import SUMMARY_SYSTEM_PROMPT


class FakeProvider:
    name = "Fake"

    def __init__(self) -> None:
        self.calls = []

    async def complete(self, system, messages):
        self.calls.append((system, list(messages)))
        last = messages[-1].content
        if "please fail" in last:
            raise LLMError("The model is unavailable right now.", retryable=True)
        if system == SUMMARY_SYSTEM_PROMPT:
            return "RUNNING-SUMMARY"
        return f"Echo: {last}"


def make_client(**overrides):
    values = {"max_context_tokens": 10_000, "recent_messages_kept": 4}
    values.update(overrides)
    settings = Settings(**values)
    provider = FakeProvider()
    app = create_app(settings=settings, provider=provider)
    return TestClient(app), provider


def test_health_reports_configuration():
    client, _ = make_client()
    body = client.get("/api/health").json()

    assert body["status"] == "ok"
    assert body["api_key_configured"] is True
    assert body["context_strategy"] == "summarize"


def test_index_serves_the_frontend():
    client, _ = make_client()
    response = client.get("/")

    assert response.status_code == 200
    assert "Vega" in response.text


def test_multi_turn_history_is_sent_back_to_the_model():
    client, provider = make_client()

    first = client.post("/api/chat", json={"message": "My name is Ada."})
    assert first.status_code == 200
    conversation_id = first.json()["conversation_id"]

    client.post(
        "/api/chat",
        json={"conversation_id": conversation_id, "message": "I am building a chatbot."},
    )
    third = client.post(
        "/api/chat",
        json={"conversation_id": conversation_id, "message": "What is my name?"},
    )
    assert third.status_code == 200
    assert third.json()["context"]["strategy"] == "none"

    _, messages = provider.calls[-1]
    assert [m.content for m in messages] == [
        "My name is Ada.",
        "Echo: My name is Ada.",
        "I am building a chatbot.",
        "Echo: I am building a chatbot.",
        "What is my name?",
    ]


def test_conversations_are_isolated_from_each_other():
    client, provider = make_client()

    client.post("/api/chat", json={"message": "First thread secret"})
    second = client.post("/api/chat", json={"message": "Second thread"})
    second_id = second.json()["conversation_id"]

    client.post(
        "/api/chat",
        json={"conversation_id": second_id, "message": "What did we say?"},
    )

    _, messages = provider.calls[-1]
    assert all("First thread secret" not in m.content for m in messages)


def test_unknown_conversation_returns_404():
    client, _ = make_client()
    response = client.post(
        "/api/chat",
        json={"conversation_id": "does-not-exist", "message": "hello"},
    )

    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


@pytest.mark.parametrize(
    "payload",
    [
        {"message": ""},
        {"message": "   "},
        {"message": "x" * 9000},
        {},
    ],
)
def test_invalid_messages_are_rejected(payload):
    client, _ = make_client()
    assert client.post("/api/chat", json=payload).status_code == 422


def test_provider_error_shows_a_clear_message_and_does_not_pollute_history():
    client, _ = make_client()

    first = client.post("/api/chat", json={"message": "hello"})
    conversation_id = first.json()["conversation_id"]

    failed = client.post(
        "/api/chat",
        json={"conversation_id": conversation_id, "message": "please fail"},
    )

    assert failed.status_code == 502
    assert "unavailable" in failed.json()["detail"]

    history = client.get(f"/api/conversations/{conversation_id}").json()
    assert [m["content"] for m in history["messages"]] == ["hello", "Echo: hello"]


def test_missing_api_key_gives_a_clear_error_without_crashing():
    app = create_app(settings=Settings(gemini_api_key=None))
    client = TestClient(app)

    response = client.post("/api/chat", json={"message": "hi"})

    assert response.status_code == 502
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_long_conversation_summarises_and_reuses_the_summary():
    client, provider = make_client(
        max_context_tokens=500,
        recent_messages_kept=2,
        summary_max_chars=500,
    )

    conversation_id = None
    saw_summary = False
    for i in range(6):
        payload = {"message": f"message number {i} " + "x" * 120}
        if conversation_id:
            payload["conversation_id"] = conversation_id
        body = client.post("/api/chat", json=payload).json()
        conversation_id = body["conversation_id"]
        if body["context"]["strategy"] == "summarize":
            saw_summary = True

    assert saw_summary, "expected the context manager to summarise at least once"

    client.post(
        "/api/chat",
        json={"conversation_id": conversation_id, "message": "what did we discuss?"},
    )
    system, _ = provider.calls[-1]
    assert "RUNNING-SUMMARY" in system

    stored = client.get(f"/api/conversations/{conversation_id}").json()
    assert stored["summary"] == "RUNNING-SUMMARY"
    # The full transcript is still available for the UI.
    assert len(stored["messages"]) == 14


def test_new_chat_and_delete_flow():
    client, _ = make_client()

    created = client.post("/api/conversations").json()
    conversation_id = created["id"]
    assert client.get(f"/api/conversations/{conversation_id}").status_code == 200

    assert client.delete(f"/api/conversations/{conversation_id}").json() == {"deleted": True}
    assert client.get(f"/api/conversations/{conversation_id}").status_code == 404
