"""Tests for Feature 4b: LLM-as-a-judge turns graded answers into training labels.

A scripted fake plays all three roles (cheap model, expensive model, judge),
so these tests need no API key and no network.
"""

import asyncio
import csv

import pytest

from app.judge import Verdict, judge_messages, label_for, parse_verdict
from app.providers import ChatResult
from scripts.label_with_judge import run


# ---------- reading the judge's reply ----------

def test_parses_plain_json():
    assert parse_verdict('{"score": 9, "reason": "Same steps."}') == Verdict(9, "Same steps.")


def test_parses_json_wrapped_in_words_or_code_fences():
    text = 'Here is my grade:\n```json\n{"score": 4, "reason": "Misses the refund limit."}\n```'
    assert parse_verdict(text) == Verdict(4, "Misses the refund limit.")


@pytest.mark.parametrize("text", [
    "I think it is pretty good.",  # no JSON at all
    '{"reason": "no score"}',  # missing score
    '{"score": "great"}',  # score is not a number
    '{"score": 14, "reason": "x"}',  # outside 1-10
    '{"score": 7, "reason": ',  # broken JSON
])
def test_unreadable_verdicts_return_none(text):
    assert parse_verdict(text) is None


def test_pass_mark_decides_the_label():
    assert label_for(Verdict(8, ""), pass_mark=8) == "easy"
    assert label_for(Verdict(7, ""), pass_mark=8) == "hard"
    assert label_for(Verdict(7, ""), pass_mark=7) == "easy"


def test_judge_sees_question_reference_and_candidate():
    messages = judge_messages("Q?", "strong answer", "cheap answer")
    assert messages[0]["role"] == "system" and "JSON" in messages[0]["content"]
    assert "QUESTION:\nQ?" in messages[1]["content"]
    assert "REFERENCE ANSWER:\nstrong answer" in messages[1]["content"]
    assert "CANDIDATE ANSWER:\ncheap answer" in messages[1]["content"]


# ---------- the labelling script ----------

class ScriptedLLM:
    """Answers as the cheap or expensive model, and grades as the judge.

    `scores` maps a question to the score the judge gives its cheap answer.
    """

    def __init__(self, scores: dict[str, str]) -> None:
        self.scores = scores
        self.judge_calls = []

    async def chat(self, model, messages, **options):
        if messages[0]["role"] == "system":  # this is the judge
            self.judge_calls.append(options)
            question = messages[1]["content"].split("\n")[1]
            return ChatResult(self.scores[question], 300, 20)
        return ChatResult(f"{model.alias} answer", 20, 100)


def write_questions(path, questions):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "domain"])
        writer.writeheader()
        writer.writerows({"question": q, "domain": "support"} for q in questions)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_labels_each_question_from_the_judges_score(tmp_path):
    source, out = tmp_path / "q.csv", tmp_path / "labels.csv"
    write_questions(source, ["Opening hours?", "Design a rate limiter"])
    llm = ScriptedLLM({
        "Opening hours?": '{"score": 10, "reason": "Identical facts."}',
        "Design a rate limiter": '{"score": 3, "reason": "Ignores multiple servers."}',
    })

    asyncio.run(run(llm, source, out))

    rows = {r["question"]: r for r in read_rows(out)}
    assert rows["Opening hours?"]["label"] == "easy"
    assert rows["Design a rate limiter"]["label"] == "hard"
    assert rows["Design a rate limiter"]["judge_reason"] == "Ignores multiple servers."
    assert rows["Opening hours?"]["small_answer"] == "small answer"
    assert rows["Opening hours?"]["large_answer"] == "large answer"
    assert float(rows["Opening hours?"]["large_cost_usd"]) > float(rows["Opening hours?"]["small_cost_usd"])
    assert all(call == {"temperature": 0} for call in llm.judge_calls)  # consistent grading


def test_rerunning_skips_questions_already_labelled(tmp_path):
    source, out = tmp_path / "q.csv", tmp_path / "labels.csv"
    write_questions(source, ["A?", "B?"])
    scores = {"A?": '{"score": 9}', "B?": '{"score": 2}'}

    asyncio.run(run(ScriptedLLM(scores), source, out))
    second = ScriptedLLM(scores)
    new_rows = asyncio.run(run(second, source, out))

    assert new_rows == [] and second.judge_calls == []
    assert len(read_rows(out)) == 2  # no duplicates


def test_unreadable_judge_replies_are_left_out_not_guessed(tmp_path):
    source, out = tmp_path / "q.csv", tmp_path / "labels.csv"
    write_questions(source, ["A?", "B?"])
    asyncio.run(run(ScriptedLLM({"A?": "Looks fine to me!", "B?": '{"score": 9}'}), source, out))
    assert [r["question"] for r in read_rows(out)] == ["B?"]
