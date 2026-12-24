"""Measure what the gateway saves, and what it costs in answer quality.

Run it inside the gateway container while `docker compose up` is running:

    docker compose exec gateway python -m scripts.benchmark

For every request in data/benchmark_questions.csv, in order:
1. GATEWAY:   send it through the gateway with model "auto" (router + cache on);
2. BASELINE:  send the same question straight to the expensive model, which is
              what a company without the gateway would pay for every request;
3. JUDGE:     if the gateway's answer did not come fresh from the expensive model
              (the router chose the cheap one, or the cache answered), the judge
              scores it against the baseline answer, 1-10. 8 or more = "as good".

Progress is saved after every request to results/benchmark_rows.csv. If the
free tier's daily limit is reached, the script stops cleanly; run the same
command again later (the next day if needed) and it continues where it stopped.
When all requests are done it writes results/benchmark_report.md.

    --rpm N        AI calls per minute (default 4: free-tier Flash models allow 5)
    --limit N      only run the first N requests (a quick trial)
    --report       just rebuild the report from the saved rows
    --fresh        delete saved progress and start again
"""

import argparse
import asyncio
import csv
import json
import sys
import time
import uuid
from pathlib import Path

import httpx
import openai

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ModelInfo, get_models  # noqa: E402
from app.judge import judge_messages, parse_verdict  # noqa: E402
from app.main import is_temporary  # noqa: E402
from app.pricing import cost_usd  # noqa: E402
from app.providers import LLMClient  # noqa: E402

QUESTIONS = Path("data/benchmark_questions.csv")
RESULTS = Path("results")
ROWS = RESULTS / "benchmark_rows.csv"
STATE = RESULTS / "benchmark_state.json"
REPORT = RESULTS / "benchmark_report.md"
GATEWAY = "http://localhost:8000"
PASS_MARK = 8
# Real apps send a system prompt with every request, so the benchmark does too
# (one per kind of app). Without one, "Do you offer student discounts?" has no
# company to be about, and the models guess.
SYSTEM_PROMPTS = {
    "support": ("You are the customer support assistant for ShopKart, an online store in India that sells "
                "electronics and clothing. Answer customers' questions politely and briefly. If you do not know "
                "a store-specific detail, explain the usual process and suggest contacting ShopKart support."),
    "internal": ("You are the internal helpdesk assistant for employees of a mid-sized software company. "
                 "Answer briefly and practically. If a detail depends on company policy, say what is typical "
                 "and point to HR or IT."),
    "coding": "You are a helpful programming assistant for software engineers. Answer clearly and concisely.",
}
# The judge grades an answer against a reference answer, an easier job than writing one,
# so it runs on Flash-Lite (500 free requests a day) and leaves the Flash quota for baselines.
JUDGE_MODEL = "gemini-3.5-flash-lite"
RETRY_WAITS = [15, 30, 60, 120]  # seconds

FIELDS = ["n", "question", "domain", "kind",
          "gw_model", "gw_cache", "gw_route", "gw_cost_usd", "gw_latency_s", "gw_answer",
          "base_model", "base_cost_usd", "base_latency_s", "base_answer",
          "judge_score", "judge_reason", "verdict"]


class OutOfQuota(Exception):
    """The provider keeps refusing: most likely the daily free-tier limit."""


class Pacer:
    """Keeps AI calls under the free tier's requests-per-minute limit."""

    def __init__(self, rpm: int) -> None:
        self.gap = 60 / rpm
        self.last = 0.0

    async def wait(self) -> None:
        delay = self.last + self.gap - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        self.last = time.monotonic()


async def patiently(make_call, what: str):
    """Retry rate-limit and server errors with growing waits; give up after about 4 minutes."""
    waits = RETRY_WAITS
    for attempt in range(len(waits) + 1):
        try:
            return await make_call()
        except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError, RetryableGateway,
                httpx.TransportError) as error:  # TransportError includes timeouts talking to the gateway
            if attempt == len(waits):
                raise OutOfQuota(f"{what}: still failing after retries ({type(error).__name__})") from error
            print(f"    {what}: {type(error).__name__}, waiting {waits[attempt]}s and retrying")
            await asyncio.sleep(waits[attempt])


class RetryableGateway(Exception):
    """The gateway answered 502 because the AI provider refused (usually a rate limit)."""


def messages_for(domain: str, question: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPTS[domain]}, {"role": "user", "content": question}]


async def ask_gateway(http: httpx.AsyncClient, team: str, domain: str, question: str) -> dict:
    started = time.perf_counter()
    reply = await http.post(f"{GATEWAY}/v1/chat/completions",
                            headers={"X-Team": team, "X-Feature": "benchmark"},
                            json={"model": "auto", "messages": messages_for(domain, question)})
    return parse_gateway_reply(reply, time.perf_counter() - started)


def parse_gateway_reply(reply: httpx.Response, latency: float) -> dict:
    if reply.status_code == 502:
        raise RetryableGateway(reply.json().get("detail", ""))
    reply.raise_for_status()
    h = reply.headers
    return {"gw_model": h["X-Gateway-Model"], "gw_cache": h["X-Gateway-Cache"],
            "gw_route": h.get("X-Gateway-Route", ""), "gw_cost_usd": float(h["X-Gateway-Cost-USD"]),
            "gw_latency_s": round(latency, 3), "gw_answer": reply.json()["choices"][0]["message"]["content"]}


async def chat_large(llm: LLMClient, messages: list[dict], **options):
    """Ask the expensive model; if it is overloaded, use its configured backup, like the gateway does."""
    models = get_models()
    large = models["large"]
    try:
        return await llm.chat(large, messages, **options), large
    except Exception as error:
        if not (large.fallback and is_temporary(error)):
            raise
        backup = models[large.fallback]
        return await llm.chat(backup, messages, **options), backup


async def ask_baseline(llm: LLMClient, domain: str, question: str) -> dict:
    started = time.perf_counter()
    result, used = await chat_large(llm, messages_for(domain, question))
    return {"base_model": used.name, "base_cost_usd": cost_usd(used, result.input_tokens, result.output_tokens),
            "base_latency_s": round(time.perf_counter() - started, 3), "base_answer": result.text}


def judge_model() -> ModelInfo:
    # Prices are 0 because the judge is measurement cost, never counted as gateway cost.
    return ModelInfo(alias="judge", provider="gemini", name=JUDGE_MODEL, input_per_million=0, output_per_million=0)


async def judge(llm: LLMClient, domain: str, question: str, reference: str, candidate: str) -> dict:
    asked = f"(Asked to this assistant: {SYSTEM_PROMPTS[domain]})\n\n{question}"
    result = await llm.chat(judge_model(), judge_messages(asked, reference, candidate), temperature=0)
    verdict = parse_verdict(result.text)
    if verdict is None:
        return {"judge_score": "", "judge_reason": "unreadable judge reply", "verdict": "unjudged"}
    return {"judge_score": verdict.score, "judge_reason": verdict.reason,
            "verdict": "pass" if verdict.score >= PASS_MARK else "fail"}


def load_rows() -> list[dict]:
    if not ROWS.exists():
        return []
    with ROWS.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def write_state(**changes) -> None:
    STATE.write_text(json.dumps(read_state() | changes))


def team_for_run() -> str:
    """One team name per benchmark run, so the run starts with an empty cache and its own budget line."""
    if "team" not in read_state():
        write_state(team=f"benchmark-{uuid.uuid4().hex[:6]}")
    return read_state()["team"]


async def run(rpm: int, limit: int | None) -> bool:
    RESULTS.mkdir(exist_ok=True)
    with QUESTIONS.open(newline="", encoding="utf-8") as f:
        questions = list(csv.DictReader(f))[:limit]
    done = load_rows()
    team = team_for_run()
    llm, pacer = LLMClient(), Pacer(rpm)
    models = get_models()
    large_names = {models["large"].name} | ({models[models["large"].fallback].name} if models["large"].fallback else set())
    baselines = {r["question"]: r for r in done}  # an exact repeat reuses the baseline already paid for

    print(f"Benchmark team: {team}. {len(done)} of {len(questions)} requests already done.")
    new_file = not ROWS.exists()
    # Worst case inside the gateway: the main model and its backup each time out twice (4 x 45 s).
    async with httpx.AsyncClient(timeout=240) as http:
        with ROWS.open("a", newline="", encoding="utf-8") as out:
            return await _run_rows(questions, done, team, llm, pacer, large_names, baselines, new_file, http, out)


async def _run_rows(questions, done, team, llm, pacer, large_names, baselines, new_file, http, out) -> bool:
    """Process each request in order, saving a row as soon as it is complete."""
    writer = csv.DictWriter(out, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()
    for n, q in enumerate(questions, start=1):
        if n <= len(done):
            continue
        text, domain = q["question"], q["domain"]
        try:
            row = {"n": n, "question": text, "domain": q["domain"], "kind": q["kind"]}
            pending = read_state().get("pending")
            if pending and pending["n"] == n:
                row |= pending["gateway"]  # asking again would hit the cache this answer created
            else:
                await pacer.wait()
                row |= await patiently(lambda: ask_gateway(http, team, domain, text), "gateway")
                write_state(pending={"n": n, "gateway": {k: row[k] for k in FIELDS if k.startswith("gw_")}})

            fresh_from_large = row["gw_cache"] != "HIT" and row["gw_model"] in large_names
            prev = baselines.get(text)
            if prev:
                # Exact repeat: reuse the baseline already paid for.
                row |= {k: prev[k] for k in ("base_model", "base_cost_usd", "base_latency_s", "base_answer")}
            elif fresh_from_large:
                # The gateway's answer already IS the expensive model's answer to this exact question,
                # so it is the baseline: asking again would only spend the small daily quota.
                row |= {"base_model": row["gw_model"], "base_cost_usd": row["gw_cost_usd"],
                        "base_latency_s": row["gw_latency_s"], "base_answer": row["gw_answer"]}
            else:
                await pacer.wait()
                row |= await patiently(lambda: ask_baseline(llm, domain, text), "baseline")

            if fresh_from_large:
                row |= {"judge_score": "", "judge_reason": "answered by the expensive model itself",
                        "verdict": "pass"}
            elif prev and row["gw_answer"] == prev["gw_answer"]:
                # Same question, same answer (served from the cache): the verdict cannot change.
                row |= {k: prev[k] for k in ("judge_score", "judge_reason", "verdict")}
            else:
                await pacer.wait()
                row |= await patiently(lambda: judge(llm, domain, text, row["base_answer"], row["gw_answer"]), "judge")
        except OutOfQuota as error:
            print(f"\nStopped at request {n}: {error}.\nProgress is saved. "
                  "Run the same command again later (daily limits reset at midnight Pacific time).")
            return False
        writer.writerow(row)
        out.flush()
        write_state(pending=None)
        baselines.setdefault(text, row)
        tag = "HIT " if row["gw_cache"] == "HIT" else row["gw_model"].split("-")[-1][:5].ljust(5)
        print(f"  {n:3}/{len(questions)} {tag} {row['verdict']:8} {text[:60]}")
    return True


def pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "n/a"


def build_report() -> str:
    rows = load_rows()
    if not rows:
        return "No results yet."
    large, small = get_models()["large"].name, get_models()["small"].name
    f = lambda r, k: float(r[k] or 0)  # noqa: E731
    total = len(rows)
    base_cost = sum(f(r, "base_cost_usd") for r in rows)
    gw_cost = sum(f(r, "gw_cost_usd") for r in rows)
    hits = [r for r in rows if r["gw_cache"] == "HIT"]
    misses = [r for r in rows if r["gw_cache"] != "HIT"]
    to_small = [r for r in misses if r["gw_model"] == small]
    to_large = [r for r in misses if r["gw_model"] != small]  # expensive model or its backup
    judged = [r for r in rows if r["verdict"] in ("pass", "fail")]
    passed = [r for r in rows if r["verdict"] == "pass"]
    unjudged = [r for r in rows if r["verdict"] == "unjudged"]
    wrong_hits = [r for r in hits if r["verdict"] == "fail"]
    small_pass = [r for r in to_small if r["verdict"] == "pass"]
    saved_cache = sum(f(r, "base_cost_usd") for r in hits)
    saved_routing = sum(f(r, "base_cost_usd") - f(r, "gw_cost_usd") for r in to_small)
    lat = lambda rs, k: sorted(f(r, k) for r in rs)  # noqa: E731
    p = lambda xs, q: xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0  # noqa: E731
    base_lat, gw_lat = lat(rows, "base_latency_s"), lat(rows, "gw_latency_s")
    by_kind = {k: [r for r in rows if r["kind"] == k] for k in ("original", "paraphrase", "repeat")}

    lines = [
        "# Benchmark results", "",
        f"{total} requests ({len(by_kind['original'])} original questions, {len(by_kind['paraphrase'])} reworded, "
        f"{len(by_kind['repeat'])} exact repeats) across support, internal and coding questions.",
        f"Baseline = every request sent straight to the expensive model ({large}).",
        "Each request carries a system prompt for its kind of app (store support, internal helpdesk, coding help).", "",
        "| Metric | Result |", "|---|---|",
        f"| Cost without gateway | ${base_cost:.6f} |",
        f"| Cost with gateway | ${gw_cost:.6f} |",
        f"| **Cost saved** | **{pct(base_cost - gw_cost, base_cost)}** |",
        f"| Saved by routing / by cache | ${saved_routing:.6f} / ${saved_cache:.6f} |",
        f"| **Quality kept** (answers rated as good as the expensive model, score >= {PASS_MARK}/10) "
        f"| **{pct(len(passed), len(passed) + len([r for r in rows if r['verdict'] == 'fail']))}** |",
        f"| Requests routed to the cheap model | {pct(len(to_small), len(misses))} of non-cached |",
        f"| Cheap-model answers rated as good | {pct(len(small_pass), len(to_small))} |",
        f"| Cache hit rate | {pct(len(hits), total)} |",
        f"| Cache hits judged wrong | {len(wrong_hits)} of {len(hits)} |",
        f"| Median response time: baseline / gateway | {p(base_lat, .5):.2f}s / {p(gw_lat, .5):.2f}s |",
        f"| 95th percentile response time: baseline / gateway | {p(base_lat, .95):.2f}s / {p(gw_lat, .95):.2f}s |",
        "", "## By request type", "", "| Type | Requests | Cache hits | Quality kept |", "|---|---|---|---|",
    ]
    for kind, rs in by_kind.items():
        ok = [r for r in rs if r["verdict"] == "pass"]
        graded = [r for r in rs if r["verdict"] in ("pass", "fail")]
        lines.append(f"| {kind} | {len(rs)} | {len([r for r in rs if r['gw_cache'] == 'HIT'])} | {pct(len(ok), len(graded))} |")
    lines += ["", "## How to read this", "",
              f"- {len(to_large)} requests went to the expensive model and count as full quality without judging.",
              f"- {len(judged) - len(to_large)} answers (cheap model or cache) were scored by the judge "
              f"({JUDGE_MODEL}) against the baseline answer; {len(unjudged)} judge replies could not be read "
              "and are left out. An exact repeat answered from the cache reuses its original's verdict.",
              f"- Routing + cache explain ${saved_routing + saved_cache:.6f} of the ${base_cost - gw_cost:.6f} saved; "
              "the rest is answers from the expensive model being shorter or longer than its baseline answer "
              "(answer length varies from run to run).",
              "- The judge's own calls are measurement cost, not gateway cost, so they are not counted.",
              "- Costs use the per-token prices in config/models.yaml. The run itself used the free tier.",
              "- The judge is a lighter model than the baseline: it compares against a reference answer "
              "rather than answering itself. It is the same model family, so it may favour that style of answer.",
              ]
    backup_base = [r for r in rows if r.get("base_model") and r["base_model"] != large]
    if backup_base:
        lines.append(f"- {len(backup_base)} baseline answers came from the backup model because {large} was overloaded.")
    gw_backup = [r for r in misses if r["gw_model"] not in (large, small)]
    if gw_backup:
        lines.append(f"- {len(gw_backup)} gateway answers came from the backup model (provider fallback).")
    if wrong_hits:
        lines += ["", "## Cache hits the judge marked wrong", ""]
        lines += [f"- \"{r['question']}\" (score {r['judge_score']}): {r['judge_reason']}" for r in wrong_hits]
    fails = [r for r in to_small if r["verdict"] == "fail"]
    if fails:
        lines += ["", "## Cheap-model answers the judge marked worse", ""]
        lines += [f"- \"{r['question']}\" (score {r['judge_score']}): {r['judge_reason']}" for r in fails]
    with QUESTIONS.open(newline="", encoding="utf-8") as f:
        planned = sum(1 for _ in csv.DictReader(f))
    if len(rows) < planned:
        lines += ["", f"_Partial run: {len(rows)} of {planned} requests so far._"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rpm", type=int, default=4)  # Flash models allow 5 a minute on the free tier
    parser.add_argument("--limit", type=int)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    if args.fresh:
        for path in (ROWS, STATE, REPORT):
            path.unlink(missing_ok=True)
    finished = True if args.report else asyncio.run(run(args.rpm, args.limit))
    RESULTS.mkdir(exist_ok=True)
    REPORT.write_text(build_report(), encoding="utf-8")
    print("\n" + REPORT.read_text(encoding="utf-8"))
    print(f"Report saved to {REPORT}" + ("" if finished else " (partial: run again to finish)"))


if __name__ == "__main__":
    main()
