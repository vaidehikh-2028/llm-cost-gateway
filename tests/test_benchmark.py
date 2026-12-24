"""The benchmark script, run end to end against the real gateway with a fake AI."""

import asyncio
import csv
import time

import httpx
import openai
import pytest

import scripts.benchmark as bench
from app.providers import ChatResult

QUESTIONS = [
    ("What is the capital of France?", "original"),
    ("Design a distributed rate limiter and explain the trade-offs step by step", "original"),
    ("What is the capital of France?", "repeat"),
]


class FakeLLM:
    """Baseline answers and judge scores, without calling any provider."""

    def __init__(self, fail_after: int | None = None) -> None:
        self.calls = 0
        self.models = []
        self.fail_after = fail_after

    async def chat(self, model, messages, **options):
        self.calls += 1
        self.models.append(model.name)
        if self.fail_after is not None and self.calls > self.fail_after:
            raise openai.RateLimitError("quota", response=httpx.Response(429, request=httpx.Request("POST", "http://x")), body=None)
        if messages[0]["role"] == "system":  # the judge
            return ChatResult('{"score": 9, "reason": "Same facts."}', 300, 20)
        return ChatResult("Paris (baseline)", 10, 40)


@pytest.fixture
def bench_env(client, tmp_path, monkeypatch):
    questions = tmp_path / "q.csv"
    with questions.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["question", "domain", "kind", "original"])
        w.writeheader()
        w.writerows({"question": q, "domain": "support", "kind": k, "original": ""} for q, k in QUESTIONS)
    monkeypatch.setattr(bench, "QUESTIONS", questions)
    monkeypatch.setattr(bench, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(bench, "ROWS", tmp_path / "results" / "rows.csv")
    monkeypatch.setattr(bench, "STATE", tmp_path / "results" / "state.json")
    monkeypatch.setattr(bench, "RETRY_WAITS", [0])

    async def gateway_via_test_client(http, team, domain, question):
        started = time.perf_counter()
        reply = await asyncio.to_thread(client.post, "/v1/chat/completions",
                                        headers={"X-Team": team, "X-Feature": "benchmark"},
                                        json={"model": "auto", "messages": bench.messages_for(domain, question)})
        return bench.parse_gateway_reply(reply, time.perf_counter() - started)

    monkeypatch.setattr(bench, "ask_gateway", gateway_via_test_client)
    return monkeypatch


def test_full_run_measures_cost_cache_and_quality(bench_env):
    llm = FakeLLM()
    bench_env.setattr(bench, "LLMClient", lambda: llm)

    assert asyncio.run(bench.run(rpm=6000, limit=None)) is True

    rows = bench.load_rows()
    assert [r["gw_cache"] for r in rows] == ["MISS", "MISS", "HIT"]  # the exact repeat came from the cache
    assert rows[0]["gw_model"] == "gemini-3.1-flash-lite"  # easy question: router chose the cheap model
    assert rows[1]["gw_model"] == "gemini-3.6-flash"  # hard question: expensive model
    assert rows[1]["verdict"] == "pass" and rows[1]["judge_score"] == ""  # not judged: it IS the expensive model
    assert rows[0]["judge_score"] == "9" and rows[2]["judge_score"] == "9"  # cheap and cached answers were judged
    assert rows[2]["base_answer"] == rows[0]["base_answer"]  # repeat reused the baseline: one call, not two
    assert llm.calls == 2  # q1: baseline + judge; q2: its own answer is the baseline; q3: everything reused
    assert rows[1]["base_answer"] == rows[1]["gw_answer"]
    judge_calls = [m for m in llm.models if m == bench.JUDGE_MODEL]
    assert len(judge_calls) == 1  # the judge runs on Flash-Lite, not the expensive model

    report = bench.build_report()
    assert "Cache hit rate | 33.3%" in report
    assert "Quality kept" in report and "100.0%" in report
    base = sum(float(r["base_cost_usd"]) for r in rows)
    with_gw = sum(float(r["gw_cost_usd"]) for r in rows)
    assert with_gw < base


def test_stops_cleanly_on_quota_and_resumes(bench_env):
    bench_env.setattr(bench, "LLMClient", lambda: FakeLLM(fail_after=1))
    assert asyncio.run(bench.run(rpm=6000, limit=None)) is False  # quota "ran out" during request 1's judge
    assert bench.load_rows() == []  # an unfinished request is never saved half-done

    bench_env.setattr(bench, "LLMClient", lambda: FakeLLM())  # "the next day"
    assert asyncio.run(bench.run(rpm=6000, limit=None)) is True
    rows = bench.load_rows()
    assert len(rows) == 3
    assert rows[0]["gw_cache"] == "MISS"  # the saved gateway answer was reused, not asked again (it would HIT)
    assert [r["n"] for r in rows] == ["1", "2", "3"]
    # The same team (and so the same cache) is used after resuming.
    assert rows[2]["gw_cache"] == "HIT"


def test_limit_runs_only_the_first_requests(bench_env):
    bench_env.setattr(bench, "LLMClient", lambda: FakeLLM())
    asyncio.run(bench.run(rpm=6000, limit=1))
    assert len(bench.load_rows()) == 1
    assert "Partial run: 1 of 3" in bench.build_report()


def test_question_file_is_well_formed():
    with open("data/benchmark_questions.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 120
    seen = set()
    for row in rows:
        if row["kind"] == "original":
            seen.add(row["question"])
        else:
            assert row["original"] in seen  # every repeat or rewording comes after its original


def test_baseline_uses_backup_when_large_is_overloaded(bench_env):
    class OverloadedLarge(FakeLLM):
        async def chat(self, model, messages, **options):
            if model.name == "gemini-3.6-flash":
                raise openai.InternalServerError("503", response=httpx.Response(503, request=httpx.Request("POST", "http://x")), body=None)
            return await super().chat(model, messages, **options)

    bench_env.setattr(bench, "LLMClient", lambda: OverloadedLarge())
    assert asyncio.run(bench.run(rpm=6000, limit=None)) is True
    rows = bench.load_rows()
    assert rows[0]["base_model"] == "gemini-3.8-flash"  # needed its own baseline call: backup answered
    assert "came from the backup model" in bench.build_report()


def test_gateway_timeout_is_retried_not_fatal(bench_env):
    bench_env.setattr(bench, "LLMClient", lambda: FakeLLM())
    real = bench.ask_gateway
    attempts = {"n": 0}

    async def slow_once(http, team, domain, question):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise httpx.ReadTimeout("gateway too slow")
        return await real(http, team, domain, question)

    bench_env.setattr(bench, "ask_gateway", slow_once)
    assert asyncio.run(bench.run(rpm=6000, limit=1)) is True
    assert len(bench.load_rows()) == 1


def test_every_request_carries_its_apps_system_prompt(bench_env):
    llm = FakeLLM()
    seen = []
    original = llm.chat

    async def spy(model, messages, **options):
        seen.append(messages)
        return await original(model, messages, **options)

    llm.chat = spy
    bench_env.setattr(bench, "LLMClient", lambda: llm)
    asyncio.run(bench.run(rpm=6000, limit=1))
    baseline_call = seen[0]
    assert baseline_call[0] == {"role": "system", "content": bench.SYSTEM_PROMPTS["support"]}
    judge_call = seen[1]
    assert "ShopKart" in judge_call[-1]["content"]  # the judge knows which assistant was asked


def test_every_question_domain_has_a_system_prompt():
    with open("data/benchmark_questions.csv", newline="", encoding="utf-8") as f:
        assert {row["domain"] for row in csv.DictReader(f)} <= set(bench.SYSTEM_PROMPTS)
