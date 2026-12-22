"""Regression tests for the bugs found in the full review, so they stay fixed."""

import asyncio
import csv
import os

import httpx
import openai
import psycopg
import pytest
from prometheus_client import REGISTRY

from app.assistant import ToolError, run_tool
from app.db import Store
from app.cache import conversation_text
from app.embeddings import HashingEmbedder
from app.judge import parse_verdict
from app.main import app, get_embedder, refresh_budget_gauges
from app.metrics import BUDGET_USED
from app.providers import ChatResult, ToolCall, ToolChatResult
from scripts.label_with_judge import run as label_run
from scripts.train_router import train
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
    assert reply.headers["X-Gateway-Model"] == "gemini-3.1-flash-lite"  # the budget forced the cheap one
    assert saved_usd_of_last_request() == 0.0


def test_the_routers_own_cheap_choice_still_counts_as_a_saving(client):
    reply = chat(client, model="auto", question="What is the capital of France?", headers={"X-Cache": "skip"})
    assert reply.headers["X-Gateway-Model"] == "gemini-3.1-flash-lite"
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


# ---------- second review ----------

def test_assistant_failure_still_records_what_was_spent(client, fake_llm):
    replies = [ToolChatResult("", [ToolCall("c1", "get_budget_status", "{}")], 400, 30)]

    async def first_ok_then_fail(model, messages, tools):
        if replies:
            return replies.pop(0)
        raise RuntimeError("provider went down")

    fake_llm.chat_with_tools = first_ok_then_fail
    reply = client.post("/v1/assistant", json={"question": "Which team spent the most?"})
    assert reply.status_code == 502
    with psycopg.connect(DB) as conn:
        row = conn.execute("SELECT input_tokens, output_tokens FROM requests WHERE team = 'spend-assistant'").fetchone()
    assert row == (400, 30)  # the first, successful step was paid for and is recorded


def test_budget_gauge_refreshes_for_quiet_teams(client):
    BUDGET_USED.labels(team="support").set(0.95)  # left over from last month, say
    client.portal.call(refresh_budget_gauges, app.state.store)
    assert REGISTRY.get_sample_value("gateway_budget_used_ratio", {"team": "support"}) == 0.0


def test_expired_cache_entries_are_deleted(client):
    chat(client)  # saves one answer in the cache
    with psycopg.connect(DB, autocommit=True) as conn:
        conn.execute("UPDATE cache_entries SET created_at = now() - interval '25 hours'")
    assert client.portal.call(app.state.store.delete_expired_cache, 24) == 1


@pytest.mark.parametrize("extra", [{"temperature": -1}, {"temperature": 3}, {"max_tokens": 0}])
def test_out_of_range_options_are_rejected_before_any_cost(client, fake_llm, extra):
    reply = client.post("/v1/chat/completions", headers={"X-Team": "support"},
                        json={"model": "large", "messages": [{"role": "user", "content": "Hi"}], **extra})
    assert reply.status_code == 422
    assert fake_llm.calls == []


@pytest.mark.parametrize("text", ['{"score": 7.9}', '{"score": true}', '{"score": "8/10"}'])
def test_judge_scores_that_are_not_whole_numbers_are_not_guessed(text):
    assert parse_verdict(text) is None


def test_judge_accepts_whole_number_written_as_float():
    assert parse_verdict('{"score": 8.0}').score == 8


def test_one_failing_question_does_not_stop_labelling(tmp_path):
    class FlakyLLM:
        async def chat(self, model, messages, **options):
            if "Broken?" in messages[-1]["content"]:
                raise openai.AuthenticationError("bad key", response=httpx.Response(401, request=httpx.Request("POST", "http://x")), body=None)
            if messages[0]["role"] == "system":
                return ChatResult('{"score": 9}', 1, 1)
            return ChatResult("answer", 1, 1)

    source, out = tmp_path / "q.csv", tmp_path / "labels.csv"
    with source.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question"])
        writer.writeheader()
        writer.writerows([{"question": "Broken?"}, {"question": "Fine?"}])
    rows = asyncio.run(label_run(FlakyLLM(), source, out))  # 401 fails at once: no 30 seconds of retries
    assert [r["question"] for r in rows] == ["Fine?"]


def test_training_embeds_the_same_text_as_the_gateway(tmp_path):
    seen = []

    class Recorder(HashingEmbedder):
        def embed(self, text):
            seen.append(text)
            return super().embed(text)

    questions = [f"easy question {i}" for i in range(5)] + [f"design a hard system {i}" for i in range(5)]
    train(questions, ["easy"] * 5 + ["hard"] * 5, Recorder(), "hashing", tmp_path / "r.joblib")
    assert seen[0] == conversation_text([{"role": "user", "content": "easy question 0"}])
