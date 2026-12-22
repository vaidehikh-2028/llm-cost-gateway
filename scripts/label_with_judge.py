"""Create router training labels with LLM-as-a-judge.

    python scripts/label_with_judge.py data/router_seed.csv data/router_labels.csv

For every question in the input CSV (column `question`, optional `domain`):
1. the cheap model ("small") and the expensive model ("large") both answer;
2. the judge model scores the cheap answer against the expensive one (1-10);
3. a row is written with the label: "easy" if the score is at or above the
   pass mark (default 8), otherwise "hard".

The output keeps both answers and the judge's reason, so labels can be checked
by hand. It is safe to stop and rerun: questions already in the output file
are skipped, which helps with free-tier rate limits.

Then train the router on the new labels:
    python scripts/train_router.py data/router_labels.csv
"""

import argparse
import asyncio
import csv
import sys

import openai
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_models  # noqa: E402
from app.judge import judge_messages, label_for, parse_verdict  # noqa: E402
from app.pricing import cost_usd  # noqa: E402
from app.providers import LLMClient  # noqa: E402

FIELDS = ["question", "domain", "label", "judge_score", "judge_reason",
          "small_answer", "large_answer", "small_cost_usd", "large_cost_usd"]


async def with_retries(make_call, attempts: int = 5):
    """Free tiers allow only so many requests per minute: wait and retry, doubling the wait each time."""
    for attempt in range(attempts):
        try:
            return await make_call()
        except Exception as error:  # rate limits and brief network errors
            permanent = (isinstance(error, openai.APIStatusError)
                         and error.status_code < 500 and error.status_code != 429)
            if permanent or attempt == attempts - 1:
                raise  # a bad key or bad request will not fix itself: fail now instead of waiting
            wait = 2 ** attempt * 2
            print(f"  retrying in {wait}s after: {type(error).__name__}", file=sys.stderr)
            await asyncio.sleep(wait)


async def label_one(llm, question: str, domain: str, judge_alias: str, pass_mark: int) -> dict | None:
    models = get_models()
    small, large, judge = models["small"], models["large"], models[judge_alias]
    messages = [{"role": "user", "content": question}]

    # Both models answer at the same time.
    cheap, strong = await asyncio.gather(
        with_retries(lambda: llm.chat(small, messages)),
        with_retries(lambda: llm.chat(large, messages)),
    )
    # temperature 0: the judge should grade the same way every time.
    graded = await with_retries(lambda: llm.chat(judge, judge_messages(question, strong.text, cheap.text), temperature=0))
    verdict = parse_verdict(graded.text)
    if verdict is None:
        print(f"  judge reply unreadable, skipped: {question[:60]!r}", file=sys.stderr)
        return None

    return {
        "question": question,
        "domain": domain,
        "label": label_for(verdict, pass_mark),
        "judge_score": verdict.score,
        "judge_reason": verdict.reason,
        "small_answer": cheap.text,
        "large_answer": strong.text,
        "small_cost_usd": f"{cost_usd(small, cheap.input_tokens, cheap.output_tokens):.8f}",
        "large_cost_usd": f"{cost_usd(large, strong.input_tokens, strong.output_tokens):.8f}",
    }


async def run(llm, source: Path, out: Path, judge_alias: str = "large", pass_mark: int = 8,
              concurrency: int = 2) -> list[dict]:
    with source.open(newline="", encoding="utf-8") as f:
        todo = [(r["question"], r.get("domain", "")) for r in csv.DictReader(f)]

    done = set()
    if out.exists():
        with out.open(newline="", encoding="utf-8") as f:
            done = {r["question"] for r in csv.DictReader(f)}
    todo = [(q, d) for q, d in todo if q not in done]

    limit = asyncio.Semaphore(concurrency)  # only a few questions in flight, to respect rate limits
    new_rows: list[dict] = []
    out.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out.exists()
    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()

        async def worker(index: int, question: str, domain: str) -> None:
            async with limit:
                try:
                    row = await label_one(llm, question, domain, judge_alias, pass_mark)
                except Exception as error:
                    # One question failing must not stop the others; rerun later to retry it.
                    print(f"  failed, skipped ({type(error).__name__}): {question[:60]!r}", file=sys.stderr)
                    return
            if row:
                writer.writerow(row)
                f.flush()  # saved immediately, so stopping halfway loses nothing
                new_rows.append(row)
                print(f"[{index}/{len(todo)}] {row['label']:4} score {row['judge_score']:>2}  {question[:60]}")

        await asyncio.gather(*(worker(i, q, d) for i, (q, d) in enumerate(todo, 1)))
    return new_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="CSV with a `question` column")
    parser.add_argument("out", type=Path, help="CSV to write labels to (appended to if it exists)")
    parser.add_argument("--judge", default="large", help="model alias used as the judge")
    parser.add_argument("--pass-mark", type=int, default=8, help="minimum score (1-10) for 'easy'")
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()

    rows = asyncio.run(run(LLMClient(), args.source, args.out, args.judge, args.pass_mark, args.concurrency))
    easy = sum(r["label"] == "easy" for r in rows)
    print(f"\nLabelled {len(rows)} new questions: {easy} easy, {len(rows) - easy} hard -> {args.out}")


if __name__ == "__main__":
    main()
