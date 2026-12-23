"""Live numbers for monitoring, in the format Prometheus collects.

Prometheus visits GET /metrics every few seconds and stores each number over
time; Grafana then draws charts and raises alerts from that history.

Two kinds of metric are used:
- Counter: only goes up (total requests, total dollars). Grafana turns it
  into a rate, such as "dollars per hour".
- Histogram: sorts durations into buckets, so Grafana can show percentiles
  like "95% of requests finished within 1.2 seconds".

Labels (like team="support") split a metric into separate lines on a chart.
"""

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter(
    "gateway_requests_total", "Chat requests handled by the gateway",
    ["team", "model", "cache"],  # cache: hit, miss or skip
)
COST = Counter("gateway_cost_usd_total", "Money paid to AI providers, in US dollars", ["team", "model"])
SAVED = Counter(
    "gateway_saved_usd_total", "Money saved, in US dollars",
    ["team", "source"],  # source: cache (answer reused) or routing (cheap model chosen)
)
TOKENS = Counter("gateway_tokens_total", "Tokens sent to and received from AI providers", ["model", "direction"])
ROUTES = Counter("gateway_route_decisions_total", "Model choices made by the smart router", ["model", "method"])
ERRORS = Counter("gateway_provider_errors_total", "AI provider calls that failed", ["model", "error"])
FALLBACKS = Counter("gateway_fallbacks_total", "Requests answered by a backup model because the first one failed",
                    ["from_model", "to_model"])
BUDGET_USED = Gauge("gateway_budget_used_ratio", "Share of this month's budget a team has spent (1 = all of it)", ["team"])
BUDGET_ACTIONS = Counter(
    "gateway_budget_actions_total", "Requests changed by the budget guard",
    ["team", "action"],  # warn, downgrade or block
)
LATENCY = Histogram(
    "gateway_request_duration_seconds", "Time from request received to reply sent",
    ["cache"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16),
)


def record_request(team: str, model: str, cache: str, seconds: float, cost: float, saved: float,
                   saved_source: str | None, input_tokens: int, output_tokens: int) -> None:
    """Update every metric for one finished request."""
    REQUESTS.labels(team=team, model=model, cache=cache).inc()
    LATENCY.labels(cache=cache).observe(seconds)
    if cost:
        COST.labels(team=team, model=model).inc(cost)
    if saved and saved_source:
        SAVED.labels(team=team, source=saved_source).inc(saved)
    if input_tokens:
        TOKENS.labels(model=model, direction="input").inc(input_tokens)
    if output_tokens:
        TOKENS.labels(model=model, direction="output").inc(output_tokens)
