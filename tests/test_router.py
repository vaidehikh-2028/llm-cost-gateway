"""Tests for Feature 4a: the smart router picks the cheap or the expensive model."""

from pathlib import Path

import pytest

from app.config import get_models
from app.embeddings import HashingEmbedder
from app.main import app, get_router
from app.pricing import cost_usd
from app.router import Router, rules_p_easy
from scripts.train_router import load, train

SEED = Path(__file__).resolve().parent.parent / "data" / "router_seed.csv"


def ask(client, question, model="auto", headers=None):
    return client.post("/v1/chat/completions", headers=headers or {},
                       json={"model": model, "messages": [{"role": "user", "content": question}]})


def user(text):
    return [{"role": "user", "content": text}]


# ---------- the fallback rules ----------

def test_rules_call_short_plain_questions_easy():
    assert rules_p_easy(user("What are your opening hours?")) >= 0.6


@pytest.mark.parametrize("question", [
    "Debug this: Traceback (most recent call last): KeyError 'id'",
    "Design a rate limiter for our API",
    "Compare REST and GraphQL for mobile apps",
    "```python\nprint('hi')\n```",
])
def test_rules_call_code_and_reasoning_hard(question):
    assert rules_p_easy(user(question)) < 0.6


# ---------- auto-routing through the gateway ----------

def test_auto_sends_easy_questions_to_the_cheap_model(client, fake_llm):
    response = ask(client, "How do I install Python on Windows?")
    assert response.headers["X-Gateway-Model"] == "llama-3.1-8b-instant"
    assert response.headers["X-Gateway-Route"].startswith("small; p_easy=0.80; method=rules")
    assert fake_llm.calls[0][0].alias == "small"


def test_auto_sends_hard_questions_to_the_expensive_model(client, fake_llm):
    response = ask(client, "Design a database schema for a library with loans and fines")
    assert response.headers["X-Gateway-Model"] == "openai/gpt-oss-120b"
    assert response.headers["X-Gateway-Route"].startswith("large;")


def test_a_named_model_skips_the_router(client, fake_llm):
    response = ask(client, "What are your opening hours?", model="large")
    assert "X-Gateway-Route" not in response.headers
    assert fake_llm.calls[0][0].alias == "large"


def test_routing_to_the_cheap_model_counts_as_savings(client):
    ask(client, "What are your opening hours?", headers={"X-Cache": "skip"})
    models = get_models()
    expected_saving = cost_usd(models["large"], 12, 3) - cost_usd(models["small"], 12, 3)
    total = client.get("/v1/usage").json()["total"]
    assert total["saved_usd"] == pytest.approx(expected_saving)
    assert total["cost_usd"] == pytest.approx(cost_usd(models["small"], 12, 3))


def test_routing_to_the_expensive_model_saves_nothing(client):
    ask(client, "Compare three pricing strategies for our product", headers={"X-Cache": "skip"})
    assert client.get("/v1/usage").json()["total"]["saved_usd"] == 0


def test_auto_works_with_the_cache(client, fake_llm):
    ask(client, "What payment methods do you accept?")
    second = ask(client, "What payment methods do you accept?")
    assert second.headers["X-Gateway-Cache"] == "HIT"
    assert second.headers["X-Gateway-Route"].startswith("small;")
    assert len(fake_llm.calls) == 1


def test_threshold_of_one_sends_everything_to_the_expensive_model(client, fake_llm):
    app.dependency_overrides[get_router] = lambda: Router(Path("none"), "hashing", threshold=1.0)
    ask(client, "What are your opening hours?")
    assert fake_llm.calls[0][0].alias == "large"


def test_unknown_model_error_mentions_auto(client):
    response = ask(client, "Hi", model="gpt-9000")
    assert response.status_code == 400
    assert "auto" in response.json()["detail"]


# ---------- the trained classifier ----------

@pytest.fixture
def trained_router(tmp_path):
    questions, labels = load(SEED)
    path = tmp_path / "router.joblib"
    train(questions, labels, HashingEmbedder(), "hashing", path)
    return path


def test_training_reports_cross_validated_accuracy(tmp_path):
    questions, labels = load(SEED)
    report = train(questions, labels, HashingEmbedder(), "hashing", tmp_path / "r.joblib")
    assert len(questions) == 80
    assert 0.0 <= report["accuracy"] <= 1.0
    assert (tmp_path / "r.joblib").exists()


def test_gateway_uses_the_trained_model_when_present(client, fake_llm, trained_router):
    app.dependency_overrides[get_router] = lambda: Router(trained_router, "hashing", 0.6)
    easy = ask(client, "How do I reset my VPN password?")
    hard = ask(client, "Implement an LRU cache in Java with O(1) operations and explain the design")
    assert "method=model" in easy.headers["X-Gateway-Route"]
    assert easy.headers["X-Gateway-Route"].startswith("small;")
    assert hard.headers["X-Gateway-Route"].startswith("large;")


def test_model_trained_on_a_different_embedder_is_ignored(trained_router):
    router = Router(trained_router, "sentence-transformers", 0.6)
    assert router.classifier is None  # falls back to rules instead of misreading the vectors
    assert router.route(user("What are your opening hours?"), None).method == "rules"
