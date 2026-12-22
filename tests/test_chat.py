"""Tests for Feature 1: the gateway forwards a question and returns the answer."""


def ask(client, **body):
    body.setdefault("messages", [{"role": "user", "content": "Capital of France?"}])
    return client.post("/v1/chat/completions", json=body)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_forwards_question_and_returns_openai_format(client, fake_llm):
    response = ask(client, model="small")

    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "Paris"
    assert body["usage"] == {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
    assert body["model"] == "gemini-3.1-flash-lite"  # the alias was turned into the real model name

    model, messages, _ = fake_llm.calls[0]
    assert model.provider == "gemini"
    assert messages == [{"role": "user", "content": "Capital of France?"}]


def test_uses_default_model_when_none_given(client, fake_llm):
    ask(client)
    assert fake_llm.calls[0][0].alias == "large"


def test_passes_optional_settings_through(client, fake_llm):
    ask(client, model="small", temperature=0.2, max_tokens=50)
    assert fake_llm.calls[0][2] == {"temperature": 0.2, "max_tokens": 50}


def test_rejects_unknown_model(client):
    response = ask(client, model="gpt-9000")
    assert response.status_code == 400
    assert "Unknown model" in response.json()["detail"]
