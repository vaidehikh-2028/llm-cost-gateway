"""The spending assistant: answers plain-English questions about AI costs.

It is a small AI agent that uses tool calling:
1. The AI receives the question plus descriptions of the tools below.
2. Instead of guessing, it replies "please run tool X with these arguments".
3. The gateway runs that tool (a safe, read-only database query) and sends
   the result back.
4. Steps 2-3 repeat until the AI has enough data, then it writes the answer.

The AI never writes SQL itself: it can only pick from these fixed tools, and
every argument is checked, so it cannot read or change anything else.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.budget import BudgetConfig, decide
from app.config import ModelInfo
from app.db import Store

MAX_STEPS = 6  # stop runaway loops: at most this many rounds of tool calls

SYSTEM_PROMPT = """You are a cost analyst for a company's AI gateway. Answer questions about AI spending,
savings, budgets and cache performance using ONLY the data returned by your tools.
- Always call tools to get numbers; never invent or estimate figures.
- Costs are in US dollars. Show money with a $ sign; tiny amounts may need 4-6 decimals.
- Be concise: lead with the direct answer, then the 2-4 facts that explain it.
- If the data cannot answer the question, say what is missing.
Today's date (UTC) is {today}."""

DAYS = {"type": "integer", "minimum": 1, "maximum": 365, "description": "How many days back to look (1-365)."}
TEAM = {"type": "string", "description": "Optional: only this team. Leave out for all teams."}

TOOLS = [
    {"type": "function", "function": {
        "name": "get_spend_summary",
        "description": "Requests, cost, savings and tokens over the last N days, grouped by team, model, feature or day.",
        "parameters": {"type": "object", "properties": {
            "days": DAYS,
            "group_by": {"type": "string", "enum": ["team", "model", "feature", "day"]},
            "team": TEAM,
        }, "required": ["days", "group_by"]},
    }},
    {"type": "function", "function": {
        "name": "get_budget_status",
        "description": "Every team's monthly budget: limit, spent so far this month, remaining, percent used and status.",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "get_cache_stats",
        "description": "Cache hits, total requests, and money saved by the cache and by the router over the last N days.",
        "parameters": {"type": "object", "properties": {"days": DAYS, "team": TEAM}, "required": ["days"]},
    }},
    {"type": "function", "function": {
        "name": "get_costliest_requests",
        "description": "The most expensive individual requests over the last N days (time, team, feature, model, tokens, cost).",
        "parameters": {"type": "object", "properties": {
            "days": DAYS,
            "limit": {"type": "integer", "minimum": 1, "maximum": 20, "description": "How many requests (1-20)."},
            "team": TEAM,
        }, "required": ["days"]},
    }},
]


class ToolError(Exception):
    """A bad tool request from the AI. The message is sent back so it can correct itself."""


def _days(args: dict) -> int:
    days = args.get("days")
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= 365:  # True counts as int in Python
        raise ToolError("days must be a whole number from 1 to 365")
    return days


def _team(args: dict) -> str | None:
    team = args.get("team")
    if team is not None and (not isinstance(team, str) or not team.strip()):
        raise ToolError("team must be a non-empty string, or left out")
    return team


async def run_tool(name: str, args: dict, store: Store, budgets: BudgetConfig) -> Any:
    """Run one tool safely and return its data (plain lists and dicts)."""
    if name == "get_spend_summary":
        group_by = args.get("group_by")
        if group_by not in Store.GROUPINGS:
            raise ToolError(f"group_by must be one of {sorted(Store.GROUPINGS)}")
        return await store.spend_summary(_days(args), group_by, _team(args))
    if name == "get_budget_status":
        spent = await store.month_spend_by_team()
        rows = []
        for team in sorted(set(budgets.teams) | set(spent)):
            s = decide(team, spent.get(team, 0.0), budgets)
            rows.append({"team": team, "limit_usd": s.limit_usd, "spent_usd": round(s.spent_usd, 6),
                         "remaining_usd": round(s.remaining_usd, 6), "used_percent": round(s.used_ratio * 100, 1),
                         "status": s.action})
        return rows
    if name == "get_cache_stats":
        return await store.cache_stats(_days(args), _team(args))
    if name == "get_costliest_requests":
        limit = args.get("limit", 5)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
            raise ToolError("limit must be a whole number from 1 to 20")
        return await store.costliest_requests(_days(args), limit, _team(args))
    raise ToolError(f"unknown tool '{name}'")


@dataclass
class AssistantResult:
    answer: str
    steps: list[dict] = field(default_factory=list)  # every tool the AI called, for transparency
    input_tokens: int = 0
    output_tokens: int = 0


async def ask_assistant(llm, model: ModelInfo, store: Store, budgets: BudgetConfig, question: str,
                        result: AssistantResult | None = None) -> AssistantResult:
    """Pass in `result` to keep the token counts even if a later step fails."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(today=today)},
        {"role": "user", "content": question},
    ]
    result = result if result is not None else AssistantResult(answer="")

    for _ in range(MAX_STEPS):
        reply = await llm.chat_with_tools(model, messages, TOOLS)
        result.input_tokens += reply.input_tokens
        result.output_tokens += reply.output_tokens

        if not reply.tool_calls:  # no more tools needed: this is the final answer
            result.answer = reply.text.strip()
            return result

        # Record the AI's tool requests, run each one, and send the results back.
        messages.append({"role": "assistant", "content": reply.text or None, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in reply.tool_calls
        ]})
        for call in reply.tool_calls:
            try:
                args = json.loads(call.arguments or "{}")
                if not isinstance(args, dict):
                    raise ToolError("arguments must be a JSON object")
                output = await run_tool(call.name, args, store, budgets)
                content = json.dumps(output, default=str)
                result.steps.append({"tool": call.name, "arguments": args, "ok": True})
            except (ToolError, json.JSONDecodeError) as error:
                content = json.dumps({"error": str(error)})  # let the AI see the problem and retry
                result.steps.append({"tool": call.name, "arguments": call.arguments, "ok": False, "error": str(error)})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": content})

    result.answer = "I couldn't finish that within the step limit. Try a more specific question."
    return result
