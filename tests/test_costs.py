"""Tests for Feature 2: every request's cost is calculated, saved and summed up."""

import pytest

from app.config import get_models
from app.pricing import cost_usd


def ask(client, model="small", team=None, feature=None):
    headers = {"X-Cache": "skip"}  # cost tests want every request to reach the AI
    if team:
        headers["X-Team"] = team
    if feature:
        headers["X-Feature"] = feature
    return client.post("/v1/chat/completions", headers=headers, json={
        "model": model, "messages": [{"role": "user", "content": "Hi"}],
    })


def test_cost_formula_uses_separate_input_and_output_prices():
    small = get_models()["small"]  # $0.05 per 1M input, $0.08 per 1M output
    assert cost_usd(small, 1_000_000, 0) == pytest.approx(0.05)
    assert cost_usd(small, 0, 1_000_000) == pytest.approx(0.08)
    assert cost_usd(small, 12, 3) == pytest.approx((12 * 0.05 + 3 * 0.08) / 1_000_000)


def test_reply_says_what_the_request_cost(client):
    response = ask(client, model="large")  # fake AI: 12 input + 3 output tokens
    expected = cost_usd(get_models()["large"], 12, 3)
    assert float(response.headers["X-Gateway-Cost-USD"]) == pytest.approx(expected)
    assert response.headers["X-Gateway-Model"] == "openai/gpt-oss-120b"


def test_usage_totals_per_team_and_model(client):
    ask(client, model="small", team="support")
    ask(client, model="small", team="support")
    ask(client, model="large", team="coding", feature="code-review")

    usage = client.get("/v1/usage").json()
    small_cost = cost_usd(get_models()["small"], 12, 3)
    large_cost = cost_usd(get_models()["large"], 12, 3)

    assert usage["total"]["requests"] == 3
    assert usage["total"]["tokens"] == 45
    assert usage["total"]["cost_usd"] == pytest.approx(2 * small_cost + large_cost)

    teams = {row["team"]: row for row in usage["by_team"]}
    assert teams["support"]["requests"] == 2
    assert teams["support"]["cost_usd"] == pytest.approx(2 * small_cost)
    assert teams["coding"]["cost_usd"] == pytest.approx(large_cost)
    assert usage["by_team"][0]["team"] == "coding"  # biggest spender listed first

    models = {row["model"]: row for row in usage["by_model"]}
    assert models["small"]["requests"] == 2 and models["large"]["requests"] == 1


def test_requests_without_a_team_are_still_counted(client):
    ask(client)
    usage = client.get("/v1/usage").json()
    assert usage["by_team"][0]["team"] == "unknown"


def test_usage_rejects_silly_time_ranges(client):
    assert client.get("/v1/usage?days=0").status_code == 422
    assert client.get("/v1/usage?days=1000").status_code == 422
