"""LLM-as-a-judge: an AI grades whether the cheap model's answer is good enough.

For each question, both models answer. The expensive model's answer is used
as the reference, and a judge model scores the cheap answer against it from
1 to 10. Scores at or above the pass mark make the question "easy" (the cheap
model was enough); below it, "hard".
"""

import json
import re
from dataclasses import dataclass

JUDGE_INSTRUCTIONS = """You are a strict grader comparing two answers to the same question.

The REFERENCE answer comes from a strong model. The CANDIDATE answer comes from a cheaper model.
Score the CANDIDATE from 1 to 10 for how well it serves the user compared with the REFERENCE:
- 10: as correct, complete and useful as the reference (it may be shorter or worded differently)
- 7-9: correct and useful, with small omissions a user would not mind
- 4-6: partly correct, or missing something important
- 1-3: wrong, misleading or unhelpful

Judge correctness and usefulness, not length or style. A shorter answer can score 10.
Reply with JSON only, in exactly this form:
{"score": <1-10>, "reason": "<one short sentence>"}"""


@dataclass
class Verdict:
    score: int  # 1 to 10
    reason: str


def judge_messages(question: str, reference: str, candidate: str) -> list[dict]:
    """The conversation sent to the judge model."""
    return [
        {"role": "system", "content": JUDGE_INSTRUCTIONS},
        {"role": "user", "content": f"QUESTION:\n{question}\n\nREFERENCE ANSWER:\n{reference}\n\nCANDIDATE ANSWER:\n{candidate}"},
    ]


def parse_verdict(text: str) -> Verdict | None:
    """Read the judge's JSON, tolerating extra words or code fences around it.

    Returns None when no valid score can be found, so that question is retried
    or left unlabelled rather than guessed.
    """
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        raw = data["score"]
        if isinstance(raw, bool) or float(raw) != int(float(raw)):
            return None  # true/false or 7.5 is not a valid score: retry rather than guess
        score = int(float(raw))
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    if not 1 <= score <= 10:
        return None
    return Verdict(score=score, reason=str(data.get("reason", "")).strip())


def label_for(verdict: Verdict, pass_mark: int) -> str:
    """'easy' if the cheap model's answer was good enough, otherwise 'hard'."""
    return "easy" if verdict.score >= pass_mark else "hard"
