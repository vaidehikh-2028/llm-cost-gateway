"""Tests for Feature 6: the budget guard warns, downgrades or blocks teams by monthly spend.

Spending is set up by inserting rows straight into the requests table, so each
test controls exactly how much a team has already spent this month.
"""

import os

import psycopg
import pytest
from prometheus_client import REGISTRY

from app.budget import BudgetConfig, TeamBudget, decide

CONFIG = BudgetConfig(
    warn_at=0.8,
    default=TeamBudget(monthly_usd=2.0, on_exceed="downgrade"),
    teams={"coding": TeamBudget(monthly_usd=10.0, on_exceed="block")},
)


def spend(team, dollars, days_ago=0):
    """Record that a team spent `dollars`, `days_ago` days ago."""
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        conn.execute(
            """INSERT INTO requests (created_at, team, model_alias, model_name, provider,
                                     input_tokens, output_tokens, cost_usd, latency_ms)
               VALUES (now() - make_interval(days => %s), %s, 'large', 'x', 'groq', 0, 0, %s, 0)""",
            (days_ago, team, dollars),
        )


def ask(client, team, model="large", question="Explain our onboarding steps", headers=None):
    return client.post("/v1/chat/completions", headers={"X-Team": team, "X-Cache": "skip", **(headers or {})},
                       json={"model": model, "messages": [{"role": "user", "content": question}]})


# ---------- the decision on its own ----------

@pytest.mark.parametrize("team, spent, action", [
    ("support", 0.0, "allow"),
    ("support", 1.59, "allow"),  # 79.5% of $2
    ("support", 1.60, "warn"),  # exactly 80%
    ("support", 2.00, "downgrade"),  # 100%, default rule
    ("coding", 9.99, "warn"),
    ("coding", 10.00, "block"),  # coding's own rule
    ("coding", 25.00, "block"),
])
def test_decision_follows_the_teams_rule(team, spent, action):
    assert decide(team, spent, CONFIG).action == action


def test_remaining_never_goes_below_zero():
    status = decide("support", 3.0, CONFIG)
    assert status.remaining_usd == 0.0
    assert status.used_ratio == pytest.approx(1.5)


def test_unlisted_teams_get_the_default_budget():
    assert decide("marketing", 0.0, CONFIG).limit_usd == 2.0


# ---------- through the gateway (uses config/budgets.yaml: support $5 downgrade, coding $10 block) ----------

def test_under_budget_reports_what_is_left(client):
    spend("support", 1.00)
    response = ask(client, "support")
    assert response.status_code == 200
    assert float(response.headers["X-Gateway-Budget-Remaining-USD"]) == pytest.approx(4.0, abs=1e-6)
    assert "X-Gateway-Budget-Warning" not in response.headers


def test_warning_starts_at_eighty_percent(client):
    spend("support", 4.25)  # 85% of $5
    response = ask(client, "support")
    assert response.status_code == 200
    assert response.headers["X-Gateway-Budget-Warning"] == "85% of monthly budget used"


def test_over_budget_downgrade_team_gets_the_cheap_model(client, fake_llm):
    spend("support", 5.00)
    response = ask(client, "support", model="large")
    assert response.status_code == 200
    assert response.headers["X-Gateway-Budget-Downgraded"] == "true"
    assert response.headers["X-Gateway-Model"] == "gemini-3.1-flash-lite"
    assert fake_llm.calls[0][0].alias == "small"


def test_over_budget_block_team_is_refused_with_429(client, fake_llm):
    spend("coding", 10.00)
    response = ask(client, "coding")
    assert response.status_code == 429
    assert "monthly AI budget" in response.json()["detail"]
    assert response.headers["X-Gateway-Budget-Remaining-USD"] == "0.00000000"
    assert fake_llm.calls == []  # the AI was never called, so nothing was spent


def test_blocked_team_still_gets_saved_cache_answers(client):
    question = "What is the coding style guide?"
    client.post("/v1/chat/completions", headers={"X-Team": "coding"},
                json={"model": "small", "messages": [{"role": "user", "content": question}]})
    spend("coding", 10.00)
    response = client.post("/v1/chat/completions", headers={"X-Team": "coding"},
                           json={"model": "small", "messages": [{"role": "user", "content": question}]})
    assert response.status_code == 200
    assert response.headers["X-Gateway-Cache"] == "HIT"  # free, so the budget does not apply


def test_last_months_spending_does_not_count(client):
    spend("coding", 50.00, days_ago=40)  # well before the start of this month
    assert ask(client, "coding").status_code == 200


def test_one_teams_spending_does_not_affect_another(client):
    spend("coding", 10.00)
    assert ask(client, "support").status_code == 200


def test_budget_actions_are_counted_for_monitoring(client):
    spend("coding", 10.00)
    before = REGISTRY.get_sample_value("gateway_budget_actions_total", {"team": "coding", "action": "block"}) or 0
    ask(client, "coding")
    assert REGISTRY.get_sample_value("gateway_budget_actions_total", {"team": "coding", "action": "block"}) == before + 1
    assert REGISTRY.get_sample_value("gateway_budget_used_ratio", {"team": "coding"}) == pytest.approx(1.0)


# ---------- the budgets overview ----------

def test_budgets_endpoint_lists_every_team(client):
    spend("support", 4.50)
    spend("coding", 10.00)
    spend("marketing", 0.50)  # not in the file, so it gets the default $2 budget

    teams = {row["team"]: row for row in client.get("/v1/budgets").json()["teams"]}

    assert teams["support"]["status"] == "warn" and teams["support"]["used_percent"] == 90.0
    assert teams["coding"]["status"] == "block" and teams["coding"]["remaining_usd"] == 0
    assert teams["marketing"]["limit_usd"] == 2.0 and teams["marketing"]["status"] == "allow"
    assert teams["internal"]["spent_usd"] == 0  # listed in the file even with no spending yet
