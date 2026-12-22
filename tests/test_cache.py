"""Tests for Feature 3: the semantic cache reuses answers to repeated questions.

The fake embedder matches shared words, so "similar" here means similar wording.
"""

import os

import psycopg
import pytest

from app.config import get_models, get_settings
from app.pricing import cost_usd


def ask(client, question, model="small", system=None, headers=None):
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": question})
    return client.post("/v1/chat/completions", headers=headers or {}, json={"model": model, "messages": messages})


def sql(query, params=()):
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        return conn.execute(query, params).fetchall() if query.lstrip().upper().startswith("SELECT") else conn.execute(query, params)


def test_first_question_misses_and_repeat_hits(client, fake_llm):
    first = ask(client, "How do I reset my password?")
    second = ask(client, "How do I reset my password?")

    assert first.headers["X-Gateway-Cache"] == "MISS"
    assert second.headers["X-Gateway-Cache"] == "HIT"
    assert float(second.headers["X-Gateway-Similarity"]) == pytest.approx(1.0, abs=1e-3)
    assert second.json()["choices"][0]["message"]["content"] == "Paris"  # the saved answer
    assert len(fake_llm.calls) == 1  # the AI was only paid once


def test_cache_hit_is_free_and_counts_as_savings(client):
    ask(client, "What are your opening hours?")
    hit = ask(client, "What are your opening hours?")

    assert hit.headers["X-Gateway-Cost-USD"] == "0.00000000"
    assert hit.json()["usage"]["total_tokens"] == 0

    original_cost = cost_usd(get_models()["small"], 12, 3)
    total = client.get("/v1/usage").json()["total"]
    assert total["requests"] == 2
    assert total["cache_hits"] == 1
    assert total["cost_usd"] == pytest.approx(original_cost)  # paid once
    assert total["saved_usd"] == pytest.approx(original_cost)  # and saved it on the second ask


def test_similar_question_above_threshold_hits(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "cache_similarity_threshold", 0.85)
    ask(client, "what are your opening hours")
    response = ask(client, "what are your opening hours please")
    assert response.headers["X-Gateway-Cache"] == "HIT"
    assert 0.85 <= float(response.headers["X-Gateway-Similarity"]) < 1.0


def test_unrelated_question_misses(client, fake_llm):
    ask(client, "How do I reset my password?")
    response = ask(client, "Write a poem about the monsoon")
    assert response.headers["X-Gateway-Cache"] == "MISS"
    assert len(fake_llm.calls) == 2


def test_answers_are_not_shared_between_models(client):
    ask(client, "Explain recursion", model="small")
    response = ask(client, "Explain recursion", model="large")
    assert response.headers["X-Gateway-Cache"] == "MISS"


def test_different_instructions_do_not_share_answers(client):
    ask(client, "Summarise our refund policy", system="Answer in one short sentence.")
    response = ask(client, "Summarise our refund policy",
                   system="You are a lawyer. Reply in formal legal language with full citations and detail.")
    assert response.headers["X-Gateway-Cache"] == "MISS"


def test_skip_header_forces_a_fresh_answer_and_saves_nothing(client, fake_llm):
    ask(client, "Latest order status?", headers={"X-Cache": "skip"})
    response = ask(client, "Latest order status?", headers={"X-Cache": "skip"})
    assert response.headers["X-Gateway-Cache"] == "SKIP"
    assert len(fake_llm.calls) == 2
    assert sql("SELECT COUNT(*) FROM cache_entries")[0][0] == 0


def test_old_answers_expire(client):
    ask(client, "What is the price of the premium plan?")
    sql("UPDATE cache_entries SET created_at = now() - interval '2 days'")  # older than the 24-hour limit
    response = ask(client, "What is the price of the premium plan?")
    assert response.headers["X-Gateway-Cache"] == "MISS"


def test_hits_are_counted_on_the_cache_entry(client):
    for _ in range(4):
        ask(client, "Do you ship internationally?")
    assert sql("SELECT hits FROM cache_entries")[0][0] == 3


def test_cache_can_be_switched_off(client, monkeypatch, fake_llm):
    monkeypatch.setattr(get_settings(), "cache_enabled", False)
    ask(client, "Do you ship internationally?")
    response = ask(client, "Do you ship internationally?")
    assert response.headers["X-Gateway-Cache"] == "SKIP"
    assert len(fake_llm.calls) == 2
