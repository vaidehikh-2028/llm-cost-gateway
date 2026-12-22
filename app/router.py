"""The smart router: decides whether a question is easy enough for the cheap model.

How it decides:
1. If a trained model file exists (made by scripts/train_router.py), a
   scikit-learn logistic regression predicts the probability that the cheap
   model's answer would be good enough ("p_easy").
2. If not, simple rules make the call, so the gateway works from day one.

If p_easy is at or above the threshold, the question goes to the cheap model;
otherwise to the expensive one. A higher threshold means fewer questions go
to the cheap model: safer answers, smaller savings.
"""

import math
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

CHEAP, EXPENSIVE = "small", "large"
FEATURE_VERSION = 2  # 2: trained on "user: <question>" text, matching what the gateway embeds

# Signs that a question needs real reasoning, not a quick lookup.
HARD_WORDS = re.compile(
    r"\b(analy[sz]e|compare|design|architect|debug|refactor|optimi[sz]e|prove|derive|"
    r"trade-?offs?|step by step|explain why|why does|implement|algorithm|complexity|"
    r"strategy|evaluate|critique|plan)\b", re.I)
CODE = re.compile(r"```|\bdef |\bclass |;\s*$|\{\s*$|\bSELECT\b|\bimport\b|Traceback|Exception", re.I | re.M)


@dataclass
class RouteDecision:
    model_alias: str  # "small" or "large"
    p_easy: float  # how confident the router is that the cheap model is enough (0 to 1)
    method: str  # "model" (trained classifier) or "rules" (fallback)


def latest_question(messages: list[dict]) -> str:
    return next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")


def hand_features(messages: list[dict]) -> list[float]:
    """A few simple, explainable signals about the question."""
    text = latest_question(messages)
    words = len(text.split())
    return [
        math.log1p(words),  # longer questions tend to be harder (log, so 500 words is not 100x 5 words)
        1.0 if CODE.search(text) else 0.0,  # contains code or an error message
        1.0 if HARD_WORDS.search(text) else 0.0,  # asks for reasoning, design or analysis
        min(len(messages), 10) / 10,  # long conversations carry more context to reason over
    ]


def features(messages: list[dict], embedding: list[float]) -> np.ndarray:
    """What the classifier sees: the question's meaning (embedding) plus the hand features."""
    return np.concatenate([np.asarray(embedding, dtype=np.float32), hand_features(messages)])


def rules_p_easy(messages: list[dict]) -> float:
    """The fallback: short questions without code or reasoning words count as easy."""
    log_words, has_code, has_hard_words, _ = hand_features(messages)
    if has_code or has_hard_words:
        return 0.2
    return 0.8 if log_words <= math.log1p(25) else 0.4


class Router:
    def __init__(self, model_path: Path, embedder_name: str, threshold: float) -> None:
        self.threshold = threshold
        self.classifier = None
        if model_path.exists():
            saved = joblib.load(model_path)
            # Only use the file if it was trained on the same kind of embedding and features.
            if saved.get("embedder") == embedder_name and saved.get("feature_version") == FEATURE_VERSION:
                self.classifier = saved["classifier"]

    def route(self, messages: list[dict], embedding: list[float] | None) -> RouteDecision:
        if self.classifier is not None and embedding is not None:
            x = features(messages, embedding).reshape(1, -1)
            easy_column = list(self.classifier.classes_).index("easy")
            p_easy = float(self.classifier.predict_proba(x)[0, easy_column])
            method = "model"
        else:
            p_easy = rules_p_easy(messages)
            method = "rules"
        alias = CHEAP if p_easy >= self.threshold else EXPENSIVE
        return RouteDecision(alias, p_easy, method)
