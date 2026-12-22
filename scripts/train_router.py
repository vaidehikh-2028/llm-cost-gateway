"""Train the router's classifier from labelled questions.

    python scripts/train_router.py data/router_seed.csv

The CSV needs two columns: `question` and `label` (easy or hard). It prints
how accurate the classifier is on questions it did not train on (5-fold
cross-validation), then saves models/router.joblib for the gateway to load.
"""

import argparse
import csv
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.embeddings import HashingEmbedder, SentenceTransformerEmbedder  # noqa: E402
from app.cache import conversation_text  # noqa: E402
from app.router import FEATURE_VERSION, features  # noqa: E402


def load(path: Path) -> tuple[list[str], list[str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["label"] in ("easy", "hard")]
    return [r["question"] for r in rows], [r["label"] for r in rows]


def train(questions: list[str], labels: list[str], embedder, embedder_name: str, out: Path) -> dict:
    for label in ("easy", "hard"):
        if labels.count(label) < 5:
            raise SystemExit(f"Need at least 5 '{label}' examples for 5-fold cross-validation, got {labels.count(label)}.")
    # Embed the same text the gateway embeds at request time ("user: <question>"),
    # so the classifier sees the same kind of numbers in training and in use.
    conversations = [[{"role": "user", "content": q}] for q in questions]
    x = np.stack([features(m, embedder.embed(conversation_text(m))) for m in conversations])
    y = np.array(labels)
    classifier = LogisticRegression(max_iter=2000, class_weight="balanced")

    # Honest accuracy: each question is predicted by a model that never saw it.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    predicted = cross_val_predict(classifier, x, y, cv=folds)
    report = classification_report(y, predicted, output_dict=True, zero_division=0)

    classifier.fit(x, y)  # the final model learns from every example
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"classifier": classifier, "embedder": embedder_name, "feature_version": FEATURE_VERSION}, out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=Path("models/router.joblib"))
    parser.add_argument("--embedder", choices=["sentence-transformers", "hashing"], default="sentence-transformers")
    args = parser.parse_args()

    questions, labels = load(args.data)
    embedder = SentenceTransformerEmbedder() if args.embedder == "sentence-transformers" else HashingEmbedder()
    report = train(questions, labels, embedder, args.embedder, args.out)

    print(f"Trained on {len(questions)} questions ({labels.count('easy')} easy, {labels.count('hard')} hard)")
    print(f"Cross-validated accuracy: {report['accuracy']:.1%}")
    for label in ("easy", "hard"):
        r = report[label]
        print(f"  {label:4}: precision {r['precision']:.1%}, recall {r['recall']:.1%}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
