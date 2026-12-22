"""Tests for the cache safety fixes: answers never cross teams, and questions
about personal or live data, or creative requests, skip the cache automatically."""

import pytest

from app.cache_policy import skip_reason


def ask(client, question, team="support", temperature=None, headers=None):
    body = {"model": "small", "messages": [{"role": "user", "content": question}]}
    if temperature is not None:
        body["temperature"] = temperature
    return client.post("/v1/chat/completions", headers={"X-Team": team, **(headers or {})}, json=body)


# ---------- one team never receives another team's saved answer ----------

def test_teams_do_not_share_cached_answers(client, fake_llm):
    ask(client, "What is the onboarding checklist?", team="hr")
    other_team = ask(client, "What is the onboarding checklist?", team="sales")
    same_team = ask(client, "What is the onboarding checklist?", team="hr")

    assert other_team.headers["X-Gateway-Cache"] == "MISS"  # sales gets its own fresh answer
    assert same_team.headers["X-Gateway-Cache"] == "HIT"  # hr reuses its own answer
    assert len(fake_llm.calls) == 2


def test_the_cross_user_leak_is_closed_even_without_the_skip_header(client, fake_llm):
    """The original risk: someone asks about their order, and an identical
    question from someone else gets their answer. Now it always skips."""
    first = ask(client, "What is my order status?")
    second = ask(client, "What is my order status?")

    for response in (first, second):
        assert response.headers["X-Gateway-Cache"] == "SKIP"
        assert response.headers["X-Gateway-Cache-Reason"] == "personal-data"
    assert len(fake_llm.calls) == 2  # both got fresh answers; nothing was saved or reused


# ---------- automatic skip rules, through the gateway ----------

@pytest.mark.parametrize("question, reason", [
    ("Show my account balance", "personal-data"),
    ("Where is order 4839201?", "personal-data"),
    ("Send the invoice to priya.sharma@example.com", "personal-data"),
    ("Is the payment service down right now?", "live-data"),
    ("What is the latest version of the app?", "live-data"),
    ("What are today's top tickets?", "live-data"),
])
def test_risky_questions_skip_the_cache_with_a_reason(client, question, reason):
    response = ask(client, question)
    assert response.headers["X-Gateway-Cache"] == "SKIP"
    assert response.headers["X-Gateway-Cache-Reason"] == reason


def test_creative_requests_skip_the_cache(client):
    response = ask(client, "Suggest names for our new product", temperature=1.0)
    assert response.headers["X-Gateway-Cache-Reason"] == "creative"


def test_app_requested_skip_is_reported_as_requested(client):
    response = ask(client, "How do I reset my password?", headers={"X-Cache": "skip"})
    assert response.headers["X-Gateway-Cache-Reason"] == "requested"


def test_safe_questions_are_still_cached(client):
    """'my password' is generic how-to help, not personal records, so it stays cacheable."""
    ask(client, "How do I reset my password?")
    assert ask(client, "How do I reset my password?").headers["X-Gateway-Cache"] == "HIT"


# ---------- the rules on their own ----------

@pytest.mark.parametrize("question", [
    "How do I reset my password?",
    "What are your opening hours?",
    "Explain what recursion is",
    "Do you know how to export a report?",  # "know" must not match the word "now"
    "What is your refund policy?",
])
def test_rules_allow_generic_questions(question):
    assert skip_reason([{"role": "user", "content": question}], temperature=None) is None


def test_rules_check_the_latest_user_message_only():
    messages = [
        {"role": "user", "content": "What is my order status?"},
        {"role": "assistant", "content": "It shipped."},
        {"role": "user", "content": "What is your refund policy?"},
    ]
    assert skip_reason(messages, temperature=None) is None


def test_low_temperature_is_not_creative():
    assert skip_reason([{"role": "user", "content": "Explain recursion"}], temperature=0.2) is None
