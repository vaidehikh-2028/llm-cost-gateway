"""Regression tests for the bugs found in the full review, so they stay fixed."""

import asyncio
import os

import psycopg
import pytest

from app.assistant import ToolError, run_tool
from app.db import Store
from app.main import app, get_embedder
from app.providers import ChatResult
from tests.test_budget import spend

DB = os.environ["DATABASE_URL"]


def chat(client, team="support", model="large", question="What is the capital of France?", headers=None):
    return client.post("/v1/chat/completions", headers={"X-Team": team, **(headers or {})},
                       json={"model": model, "messages": [{"role": "user", "content": question}]})


def saved_usd_of_last_request():
    with psycopg.connect(DB) as conn:
        return float(conn.execute("SELECT saved_usd FROM requests ORDER BY id DESC LIMIT 1").fetchone()[0])


# Bug 1: a dict-rows query used to change the pooled connection for every later query.
def test_reused_connection_still_returns_plain_rows(client):
    async def run():
        store = Store(DB)
        store.pool._min_size = store.pool._max_size = 1  # force every query onto the same connection
        await store.open()
        try:
            await store.usage(30)
            await store.cache_stats(7)
            return await store.month_spend("support")  # crashed with KeyError: 0 before the fix
        finally:
            await store.close()

    assert asyncio.run(run()) == 0.0


# Bug 2: an answer cut off by max_tokens used to be saved and reused as if complete.
def test_cut_off_answers_are_not_cached(client, fake_llm):
    async def cut_off(model, messages, **options):
        fake_llm.calls.append((model, messages, options))
        return ChatResult(text="Par", input_tokens=12, output_tokens=1, finish_reason="length")

    fake_llm.chat = cut_off
    first = chat(client)
    assert first.json()["choices"][0]["finish_reason"] == "length"
    second = chat(client)
    assert second.headers["X-Gateway-Cache"] == "MISS"  # not served from the cache
    assert len(fake_llm.calls) == 2


# Bug 4: a budget downgrade used to be counted as money saved by the router.
def test_budget_downgrade_is_not_counted_as_a_routing_saving(client):
    spend("support", 6.0)  # over support's $5 budget, which downgrades
    reply = chat(client, model="auto", question="Explain step by step why our design trades latency for cost",
                 headers={"X-Cache": "skip"})
    assert reply.headers["X-Gateway-Route"].startswith("large")  # the router wanted the strong model
    assert reply.headers["X-Gateway-Model"] == "llama-3.1-8b-instant"  # the budget forced the cheap one
    assert saved_usd_of_last_request() == 0.0


def test_the_routers_own_cheap_choice_still_counts_as_a_saving(client):
    reply = chat(client, model="auto", question="What is the capital of France?", headers={"X-Cache": "skip"})
    assert reply.headers["X-Gateway-Model"] == "llama-3.1-8b-instant"
    assert saved_usd_of_last_request() > 0


# Bug 5: the spending assistant used to ignore its own budget.
def test_assistant_stops_when_its_budget_is_used(client):
    spend("spend-assistant", 2.5)  # over the default $2 budget
    reply = client.post("/v1/assistant", json={"question": "Which team spent the most?"})
    assert reply.status_code == 429


# Bug 6: a broken embedding model used to fail the whole request with a 500.
def test_request_still_answered_when_embedding_fails(client):
    class BrokenEmbedder:
        def embed(self, text):
            raise RuntimeError("model download failed")

    app.dependency_overrides[get_embedder] = lambda: BrokenEmbedder()
    reply = chat(client)
    assert reply.status_code == 200
    assert reply.headers["X-Gateway-Cache"] == "SKIP"
    assert reply.headers["X-Gateway-Cache-Reason"] == "embedding-error"


# Bug 7: an empty message list used to reach the provider (and fail with a 502).
def test_empty_message_list_is_rejected(client, fake_llm):
    reply = client.post("/v1/chat/completions", headers={"X-Team": "support"},
                        json={"model": "large", "messages": []})
    assert reply.status_code == 422
    assert fake_llm.calls == []


# Bug 9: any text was accepted as a team name, and every new name became a new metric series.
@pytest.mark.parametrize("team", ["", "a b", "x" * 65, "team\"}"])
def test_bad_team_names_are_rejected(client, team):
    assert chat(client, team=team).status_code == 400


# Bug 10: True passed the "whole number" check, because bool is a kind of int in Python.
def test_true_is_not_accepted_as_a_number_of_days(client):
    with pytest.raises(ToolError):
        client.portal.call(run_tool, "get_cache_stats", {"days": True}, Store(DB), None)
