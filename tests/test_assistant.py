"""Tests for Feature 7: the spending assistant answers questions by calling safe tools.

A scripted fake plays the AI: each reply is either a list of tool calls or a
final answer, so these tests check the whole agent loop without an API key.
"""

import json
import os

import psycopg
import pytest

from app.assistant import MAX_STEPS, TOOLS, ToolError, run_tool
from app.budget import BudgetConfig, TeamBudget
from app.providers import ToolCall, ToolChatResult


def spend(team, dollars, model="large", feature=None, saved=0.0, cache_hit=False, days_ago=0):
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        conn.execute(
            """INSERT INTO requests (created_at, team, feature, model_alias, model_name, provider,
                                     input_tokens, output_tokens, cost_usd, latency_ms, saved_usd, cache_hit)
               VALUES (now() - make_interval(days => %s), %s, %s, %s, 'x', 'groq', 100, 50, %s, 10, %s, %s)""",
            (days_ago, team, feature, model, dollars, saved, cache_hit),
        )


def calls(*items):
    """A reply asking for tools: calls(("get_budget_status", {}), ...)."""
    return ToolChatResult("", [ToolCall(f"call_{i}", name, json.dumps(args) if isinstance(args, dict) else args)
                               for i, (name, args) in enumerate(items)], 400, 30)


def answer(text):
    return ToolChatResult(text, [], 600, 80)


class ScriptedAgent:
    """Replies in order from a script and keeps every conversation it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.conversations = []

    async def chat_with_tools(self, model, messages, tools):
        self.conversations.append([dict(m) for m in messages])
        return self.replies.pop(0)


def tool_results(conversation):
    return [json.loads(m["content"]) for m in conversation if m["role"] == "tool"]


def ask(client, question):
    return client.post("/v1/assistant", json={"question": question})


# ---------- the agent loop through the gateway ----------

def test_agent_calls_a_tool_then_answers_from_real_data(client, fake_llm):
    spend("support", 0.30)
    spend("coding", 1.20)
    spend("coding", 0.50)
    agent = ScriptedAgent(
        calls(("get_spend_summary", {"days": 7, "group_by": "team"})),
        answer("Coding spent the most: $1.70 over 2 requests."),
    )
    fake_llm.chat_with_tools = agent.chat_with_tools

    response = ask(client, "Which team spent the most this week?")

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Coding spent the most: $1.70 over 2 requests."
    assert body["tools_used"] == [{"tool": "get_spend_summary", "arguments": {"days": 7, "group_by": "team"}, "ok": True}]

    # The AI's second turn received the real numbers from the database.
    rows = tool_results(agent.conversations[1])[0]
    assert rows[0]["team"] == "coding" and rows[0]["cost_usd"] == pytest.approx(1.70)
    assert rows[1]["team"] == "support" and rows[0]["requests"] == 2


def test_the_ai_sees_the_tool_list_and_instructions(client, fake_llm):
    agent = ScriptedAgent(answer("No data yet."))
    fake_llm.chat_with_tools = agent.chat_with_tools
    ask(client, "How much did we spend?")
    system = agent.conversations[0][0]
    assert system["role"] == "system" and "never invent" in system["content"]
    assert {t["function"]["name"] for t in TOOLS} == {
        "get_spend_summary", "get_budget_status", "get_cache_stats", "get_costliest_requests"}


def test_several_tools_in_one_step(client, fake_llm):
    spend("support", 0.10, saved=0.05, cache_hit=True)
    agent = ScriptedAgent(
        calls(("get_budget_status", {}), ("get_cache_stats", {"days": 30})),
        answer("Budgets are fine and the cache saved $0.05."),
    )
    fake_llm.chat_with_tools = agent.chat_with_tools

    body = ask(client, "Are budgets OK, and is the cache helping?").json()

    budgets, cache = tool_results(agent.conversations[1])
    assert {row["team"] for row in budgets} >= {"support", "coding", "internal"}
    assert cache["hits"] == 1 and cache["saved_by_cache_usd"] == pytest.approx(0.05)
    assert [s["tool"] for s in body["tools_used"]] == ["get_budget_status", "get_cache_stats"]


def test_bad_arguments_go_back_to_the_ai_so_it_can_fix_them(client, fake_llm):
    agent = ScriptedAgent(
        calls(("get_spend_summary", {"days": 7, "group_by": "colour"})),
        calls(("get_spend_summary", {"days": 7, "group_by": "model"})),
        answer("Fixed."),
    )
    fake_llm.chat_with_tools = agent.chat_with_tools

    body = ask(client, "Spend by model?").json()

    error = tool_results(agent.conversations[1])[0]
    assert "group_by must be one of" in error["error"]
    assert body["tools_used"][0]["ok"] is False and body["tools_used"][1]["ok"] is True


def test_unknown_tools_and_broken_json_are_reported_not_crashed(client, fake_llm):
    agent = ScriptedAgent(
        calls(("delete_everything", {}), ("get_cache_stats", "{not json")),
        answer("Sorry."),
    )
    fake_llm.chat_with_tools = agent.chat_with_tools
    body = ask(client, "Anything").json()
    assert [s["ok"] for s in body["tools_used"]] == [False, False]
    assert "unknown tool" in body["tools_used"][0]["error"]


def test_step_limit_stops_a_looping_agent(client, fake_llm):
    agent = ScriptedAgent(*[calls(("get_budget_status", {})) for _ in range(MAX_STEPS)])
    fake_llm.chat_with_tools = agent.chat_with_tools
    body = ask(client, "Loop forever").json()
    assert "step limit" in body["answer"]
    assert len(body["tools_used"]) == MAX_STEPS


def test_the_assistants_own_cost_is_tracked(client, fake_llm):
    agent = ScriptedAgent(calls(("get_budget_status", {})), answer("All good."))
    fake_llm.chat_with_tools = agent.chat_with_tools

    body = ask(client, "Budgets?").json()

    teams = {row["team"]: row for row in client.get("/v1/usage").json()["by_team"]}
    assert teams["spend-assistant"]["tokens"] == (400 + 30) + (600 + 80)  # both rounds counted
    assert teams["spend-assistant"]["cost_usd"] == pytest.approx(body["cost_usd"])


def test_empty_question_is_rejected(client):
    assert ask(client, "   ").status_code == 400


def test_provider_failure_returns_502(client, fake_llm):
    async def broken(*args, **kwargs):
        raise ConnectionError("down")
    fake_llm.chat_with_tools = broken
    assert ask(client, "Spend?").status_code == 502


# ---------- the tools on their own ----------

BUDGETS = BudgetConfig(warn_at=0.8, default=TeamBudget(monthly_usd=2, on_exceed="downgrade"), teams={})


def tool(client, name, args):
    store = client.app.state.store
    return client.portal.call(run_tool, name, args, store, BUDGETS)  # run on the app's own event loop


def test_spend_by_day_is_in_date_order(client):
    spend("support", 0.2, days_ago=2)
    spend("support", 0.1, days_ago=0)
    rows = tool(client, "get_spend_summary", {"days": 7, "group_by": "day"})
    assert [r["day"] for r in rows] == sorted(r["day"] for r in rows) and len(rows) == 2


def test_team_filter_and_feature_grouping(client):
    spend("support", 0.2, feature="chatbot")
    spend("support", 0.1)
    spend("coding", 0.9, feature="review")
    rows = tool(client, "get_spend_summary", {"days": 7, "group_by": "feature", "team": "support"})
    assert {r["feature"] for r in rows} == {"chatbot", "(none)"}


def test_costliest_requests_are_sorted_and_limited(client):
    for dollars in (0.1, 0.5, 0.3):
        spend("support", dollars)
    rows = tool(client, "get_costliest_requests", {"days": 1, "limit": 2})
    assert [r["cost_usd"] for r in rows] == pytest.approx([0.5, 0.3])


def test_old_requests_fall_outside_the_window(client):
    spend("support", 0.4, days_ago=20)
    assert tool(client, "get_cache_stats", {"days": 7})["requests"] == 0


@pytest.mark.parametrize("name, args, message", [
    ("get_spend_summary", {"days": 7, "group_by": "team; DROP TABLE requests"}, "group_by must be one of"),
    ("get_spend_summary", {"days": 0, "group_by": "team"}, "days must be"),
    ("get_cache_stats", {"days": "seven"}, "days must be"),
    ("get_costliest_requests", {"days": 7, "limit": 500}, "limit must be"),
    ("get_cache_stats", {"days": 7, "team": ""}, "team must be"),
])
def test_invalid_arguments_are_refused(client, name, args, message):
    with pytest.raises(ToolError, match=message):
        tool(client, name, args)


def test_sql_in_a_team_name_is_treated_as_plain_text(client):
    spend("support", 0.1)
    rows = tool(client, "get_spend_summary", {"days": 7, "group_by": "team", "team": "x' OR '1'='1"})
    assert rows == []  # matched no team, and the table is untouched
    assert tool(client, "get_cache_stats", {"days": 7})["requests"] == 1
