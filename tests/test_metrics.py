"""Tests for Feature 5: live metrics, provider errors, and the monitoring config files."""

import json
import re
from pathlib import Path

import pytest
import yaml
from prometheus_client import REGISTRY

from app.config import get_models
from app.pricing import cost_usd

ROOT = Path(__file__).resolve().parent.parent


def value(name, **labels):
    """Current value of a metric (0 if it has never been recorded)."""
    return REGISTRY.get_sample_value(name, labels) or 0.0


def ask(client, question, model="small", team="support", headers=None):
    return client.post("/v1/chat/completions", headers={"X-Team": team, **(headers or {})},
                       json={"model": model, "messages": [{"role": "user", "content": question}]})


# ---------- metrics go up when requests are handled ----------

def test_metrics_endpoint_is_served(client):
    body = client.get("/metrics/").text
    assert "gateway_requests_total" in body and "gateway_cost_usd_total" in body


def test_a_miss_records_request_cost_tokens_and_latency(client):
    before = {
        "requests": value("gateway_requests_total", team="metrics-a", model="small", cache="miss"),
        "cost": value("gateway_cost_usd_total", team="metrics-a", model="small"),
        "tokens_in": value("gateway_tokens_total", model="small", direction="input"),
        "latency": value("gateway_request_duration_seconds_count", cache="miss"),
    }
    ask(client, "What payment methods do you take?", team="metrics-a")

    assert value("gateway_requests_total", team="metrics-a", model="small", cache="miss") == before["requests"] + 1
    assert value("gateway_cost_usd_total", team="metrics-a", model="small") - before["cost"] == pytest.approx(
        cost_usd(get_models()["small"], 12, 3))
    assert value("gateway_tokens_total", model="small", direction="input") == before["tokens_in"] + 12
    assert value("gateway_request_duration_seconds_count", cache="miss") == before["latency"] + 1


def test_a_cache_hit_records_savings_and_no_cost(client):
    ask(client, "Do you offer gift cards?", team="metrics-b")
    cost_before = value("gateway_cost_usd_total", team="metrics-b", model="small")
    ask(client, "Do you offer gift cards?", team="metrics-b")

    assert value("gateway_requests_total", team="metrics-b", model="small", cache="hit") == 1
    assert value("gateway_cost_usd_total", team="metrics-b", model="small") == cost_before  # hit paid nothing
    assert value("gateway_saved_usd_total", team="metrics-b", source="cache") == pytest.approx(
        cost_usd(get_models()["small"], 12, 3))


def test_router_decisions_and_routing_savings_are_counted(client):
    before = value("gateway_route_decisions_total", model="small", method="rules")
    ask(client, "What is JSON?", model="auto", team="metrics-c", headers={"X-Cache": "skip"})
    models = get_models()
    assert value("gateway_route_decisions_total", model="small", method="rules") == before + 1
    assert value("gateway_saved_usd_total", team="metrics-c", source="routing") == pytest.approx(
        cost_usd(models["large"], 12, 3) - cost_usd(models["small"], 12, 3))


def test_skipped_requests_are_labelled_skip(client):
    ask(client, "Show my account balance", team="metrics-d")
    assert value("gateway_requests_total", team="metrics-d", model="small", cache="skip") == 1


# ---------- a failing provider is counted and answered cleanly ----------

def test_provider_failure_returns_502_and_is_counted(client, fake_llm):
    async def broken(*args, **kwargs):
        raise TimeoutError("provider took too long")
    fake_llm.chat = broken
    before = value("gateway_provider_errors_total", model="small", error="TimeoutError")

    response = ask(client, "What is your returns address?", team="metrics-e")

    assert response.status_code == 502
    assert "TimeoutError" in response.json()["detail"]
    assert value("gateway_provider_errors_total", model="small", error="TimeoutError") == before + 1
    assert client.get("/v1/usage").json()["total"]["requests"] == 0  # nothing billed for a failed call


# ---------- the dashboard and alerts only use metrics that exist ----------

def defined_metric_names():
    """Every series name the gateway publishes, including histogram parts."""
    names = set()
    for collector_metrics in REGISTRY.collect():
        if collector_metrics.name.startswith("gateway_"):
            names.add(collector_metrics.name)
            for sample in collector_metrics.samples:
                names.add(sample.name)
    names |= {"gateway_request_duration_seconds_bucket"}  # buckets exist once anything is observed
    return names


def used_metric_names(text):
    return set(re.findall(r"\bgateway_[a-z_]+", text))


def test_every_dashboard_query_uses_a_real_metric():
    dashboard = json.loads((ROOT / "monitoring/grafana/dashboards/llm-cost-gateway.json").read_text())
    queries = [t["expr"] for p in dashboard["panels"] for t in p["targets"]]
    assert len(dashboard["panels"]) == 11
    assert used_metric_names(" ".join(queries)) <= defined_metric_names()
    assert all(p["datasource"]["uid"] == "prometheus" for p in dashboard["panels"])


def test_every_alert_uses_a_real_metric():
    rules = yaml.safe_load((ROOT / "monitoring/prometheus/alerts.yml").read_text())["groups"][0]["rules"]
    assert {r["alert"] for r in rules} == {"HighAISpend", "TeamSpendSpike", "LowCacheHitRate", "ProviderErrors", "SlowResponses",
                                        "BudgetNearlyUsed", "BudgetBlockingRequests"}
    assert used_metric_names(" ".join(r["expr"] for r in rules)) <= defined_metric_names()
    assert all(r["expr"].count("(") == r["expr"].count(")") for r in rules)  # brackets balanced


def test_prometheus_scrapes_the_gateway_and_loads_the_alerts():
    config = yaml.safe_load((ROOT / "monitoring/prometheus/prometheus.yml").read_text())
    job = config["scrape_configs"][0]
    assert job["static_configs"][0]["targets"] == ["gateway:8000"]
    assert job["metrics_path"] == "/metrics/"
    assert config["rule_files"] == ["/etc/prometheus/alerts.yml"]
