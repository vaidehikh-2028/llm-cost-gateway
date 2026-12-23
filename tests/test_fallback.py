"""Provider fallback: an overloaded model is replaced by its backup instead of failing."""

import httpx
import openai
import pytest

from app.config import ModelInfo, get_models, get_settings
from app.pricing import cost_usd
from app.providers import ChatResult


def overloaded(status=503):
    request = httpx.Request("POST", "http://provider")
    cls = openai.RateLimitError if status == 429 else openai.InternalServerError
    return cls("overloaded", response=httpx.Response(status, request=request), body=None)


def ask(client, model="large"):
    return client.post("/v1/chat/completions", headers={"X-Team": "support", "X-Cache": "skip"},
                       json={"model": model, "messages": [{"role": "user", "content": "Hi"}]})


def failing_for(fake_llm, failing_name, error):
    async def chat(model, messages, **options):
        fake_llm.calls.append((model, messages, options))
        if model.name == failing_name:
            raise error
        return ChatResult("Paris", 12, 3)
    fake_llm.chat = chat


@pytest.mark.parametrize("status", [503, 429])
def test_overloaded_model_falls_back_to_its_backup(client, fake_llm, status):
    failing_for(fake_llm, "gemini-3.6-flash", overloaded(status))
    reply = ask(client)
    assert reply.status_code == 200
    assert reply.headers["X-Gateway-Model"] == "gemini-3.8-flash"
    assert reply.headers["X-Gateway-Fallback"].startswith("gemini-3.6-flash -> gemini-3.8-flash")
    assert [m.name for m, _, _ in fake_llm.calls] == ["gemini-3.6-flash", "gemini-3.8-flash"]
    # Cost uses the backup model's prices, because that is the model that was paid.
    backup = get_models()["large-backup"]
    assert float(reply.headers["X-Gateway-Cost-USD"]) == pytest.approx(cost_usd(backup, 12, 3))


def test_bad_key_is_not_retried_on_the_backup(client, fake_llm):
    request = httpx.Request("POST", "http://provider")
    failing_for(fake_llm, "gemini-3.6-flash",
                openai.AuthenticationError("bad key", response=httpx.Response(401, request=request), body=None))
    assert ask(client).status_code == 502
    assert len(fake_llm.calls) == 1  # the backup uses the same key, so it would fail too


def test_model_without_fallback_still_returns_502(client, fake_llm):
    failing_for(fake_llm, "gemini-3.1-flash-lite", overloaded())
    assert ask(client, model="small").status_code == 502


def test_both_failing_returns_502(client, fake_llm):
    async def chat(model, messages, **options):
        fake_llm.calls.append((model, messages, options))
        raise overloaded()
    fake_llm.chat = chat
    reply = ask(client)
    assert reply.status_code == 502
    assert "backup" in reply.json()["detail"]


def test_fallback_answers_are_cached_under_the_original_slot(client, fake_llm):
    failing_for(fake_llm, "gemini-3.6-flash", overloaded())
    q = {"model": "large", "messages": [{"role": "user", "content": "What is the capital of France please"}]}
    client.post("/v1/chat/completions", headers={"X-Team": "support"}, json=q)
    second = client.post("/v1/chat/completions", headers={"X-Team": "support"}, json=q)
    assert second.headers["X-Gateway-Cache"] == "HIT"


def test_config_rejects_a_fallback_that_does_not_exist(tmp_path, monkeypatch):
    bad = tmp_path / "models.yaml"
    bad.write_text("models:\n  large:\n    provider: gemini\n    name: x\n    input_per_million: 1\n"
                   "    output_per_million: 1\n    fallback: nowhere\n")
    monkeypatch.setenv("MODELS_FILE", str(bad))
    get_settings.cache_clear()
    get_models.cache_clear()
    try:
        with pytest.raises(ValueError, match="nowhere"):
            get_models()
    finally:
        monkeypatch.delenv("MODELS_FILE")
        get_settings.cache_clear()
        get_models.cache_clear()


def test_fallback_field_is_optional():
    assert ModelInfo(alias="a", provider="gemini", name="x", input_per_million=1, output_per_million=1).fallback is None


def test_slow_model_times_out_and_falls_back(client, fake_llm):
    failing_for(fake_llm, "gemini-3.6-flash", openai.APITimeoutError(request=httpx.Request("POST", "http://provider")))
    reply = ask(client)
    assert reply.status_code == 200
    assert reply.headers["X-Gateway-Model"] == "gemini-3.8-flash"
    assert "APITimeoutError" in reply.headers["X-Gateway-Fallback"]


def test_provider_calls_have_a_time_limit():
    from app.providers import PROVIDER_TIMEOUT_S, LLMClient
    for sdk_client in LLMClient()._clients.values():
        assert sdk_client.timeout == PROVIDER_TIMEOUT_S <= 60
