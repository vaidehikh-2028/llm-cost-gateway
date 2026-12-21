"""Tests for Feature 1: the gateway forwards a question and returns the answer.

A fake AI client stands in for Groq, so the tests are free, fast and need no API key.
"""

from fastapi.testclient import TestClient

from app.main import app, get_llm_client
from app.providers import ChatResult


class FakeLLM:
    """Records what it was asked and replies with a fixed answer."""

    def __init__(self) -> None:
        self.calls = []

    async def chat(self, model, messages, **options):
        self.calls.append((model, messages, options))
        return ChatResult(text="Paris", input_tokens=12, output_tokens=3)


def make_client():
    fake = FakeLLM()
    app.dependency_overrides[get_llm_client] = lambda: fake
    return TestClient(app), fake


def test_health():
    client, _ = make_client()
    assert client.get("/health").json() == {"status": "ok"}


def test_forwards_question_and_returns_openai_format():
    client, fake = make_client()
    response = client.post("/v1/chat/completions", json={
        "model": "small",
        "messages": [{"role": "user", "content": "Capital of France?"}],
    })

    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "Paris"
    assert body["usage"] == {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
    assert body["model"] == "llama-3.1-8b-instant"  # the alias was turned into the real model name

    model, messages, _ = fake.calls[0]
    assert model.provider == "groq"
    assert messages == [{"role": "user", "content": "Capital of France?"}]


def test_uses_default_model_when_none_given():
    client, fake = make_client()
    client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}]})
    assert fake.calls[0][0].alias == "large"


def test_passes_optional_settings_through():
    client, fake = make_client()
    client.post("/v1/chat/completions", json={
        "model": "small", "temperature": 0.2, "max_tokens": 50,
        "messages": [{"role": "user", "content": "Hi"}],
    })
    assert fake.calls[0][2] == {"temperature": 0.2, "max_tokens": 50}


def test_rejects_unknown_model():
    client, _ = make_client()
    response = client.post("/v1/chat/completions", json={
        "model": "gpt-9000", "messages": [{"role": "user", "content": "Hi"}],
    })
    assert response.status_code == 400
    assert "Unknown model" in response.json()["detail"]
