"""When the cache must NOT be used, even if the app did not ask to skip it.

A saved answer is only safe to reuse if it would be correct for anyone who
asks, at any time in the next few hours. These rules catch the common cases
where it would not be, so the gateway stays safe even when an app developer
forgets to send `X-Cache: skip`.
"""

import re

# (reason, pattern) pairs, checked against the user's latest message.
# Patterns use \b word boundaries, so "now" matches "right now" but not "know".
RULES: list[tuple[str, re.Pattern]] = [
    # The answer depends on WHO is asking: their own records.
    ("personal-data", re.compile(
        r"\bmy\s+(order|orders|account|balance|booking|ticket|bill|invoice|payment|subscription|"
        r"status|profile|history|refund|delivery|application|salary|leave|data)\b", re.I)),
    # Personal identifiers in the question itself (an email address or a long ID number).
    ("personal-data", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|\b\d{6,}\b")),
    # The answer depends on WHEN it is asked.
    ("live-data", re.compile(
        r"\b(right now|now|today|tonight|tomorrow|yesterday|currently|current|latest|"
        r"this (week|month|year)|at the moment)\b", re.I)),
]

# Above this temperature the app is asking for varied, creative answers, so a
# repeated answer would defeat the purpose.
CREATIVE_TEMPERATURE = 0.7


def skip_reason(messages: list[dict], temperature: float | None) -> str | None:
    """Why this request must skip the cache, or None if caching is safe."""
    if temperature is not None and temperature > CREATIVE_TEMPERATURE:
        return "creative"
    latest_question = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    for reason, pattern in RULES:
        if pattern.search(latest_question):
            return reason
    return None
