"""Record LightGBM's Reddit test results before and after contractions were expanded.

"Before" is the model and cleaning from the imported code (commit 53083cf).
"After" is the current model and src/text_cleaning.py. Both are scored on the
same rows of data/raw/test.csv. Writes results/lightgbm_cleaning_change.json.

Run from the repo root after `dvc repro`:  python -m scripts.record_cleaning_change
"""
import json
import pickle
import re
import subprocess

import pandas as pd

from src.model.metrics import classification_metrics
from src.text_cleaning import clean_comment, ensure_nltk_data
from src import text_cleaning
from src.utils import ROOT

BEFORE_COMMIT = "53083cf"
EXAMPLES = ["I don't like this", "I don’t like this video", "This isn't good", "I can't stop watching", "Great video, thanks!"]
APP_LABELS = {-1: "negative", 0: "neutral", 1: "positive"}


def clean_comment_before(comment: str) -> str:
    """The cleaning used before this change (copied from the old flask_api/main.py)."""
    ensure_nltk_data()
    text = comment.lower().strip().replace("\n", " ")
    text = re.sub(r"[^A-Za-z0-9\s!?.,]", "", text)
    words = [w for w in text.split() if w not in text_cleaning._stop_words]
    return " ".join(text_cleaning._lemmatizer.lemmatize(w) for w in words)


def pickle_at(commit, path):
    return pickle.loads(subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT,
                                       capture_output=True, check=True).stdout)


def score(model, vectorizer, clean, texts, labels):
    preds = model.predict(vectorizer.transform([clean(t) for t in texts]))
    examples = model.predict(vectorizer.transform([clean(t) for t in EXAMPLES]))
    return classification_metrics(labels, preds), {t: APP_LABELS[int(p)] for t, p in zip(EXAMPLES, examples)}


def main():
    test = pd.read_csv(ROOT / "data" / "raw" / "test.csv")
    texts, labels = test["clean_comment"].fillna("").astype(str).tolist(), test["category"].values

    before = score(pickle_at(BEFORE_COMMIT, "lgbm_model.pkl"), pickle_at(BEFORE_COMMIT, "tfidf_vectorizer.pkl"),
                   clean_comment_before, texts, labels)
    with open(ROOT / "lgbm_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(ROOT / "tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    after = score(model, vectorizer, clean_comment, texts, labels)

    out = {
        "test_set": "Reddit comments (data/raw/test.csv)",
        "before": {"description": f"model and cleaning from commit {BEFORE_COMMIT}", "metrics": before[0], "examples": before[1]},
        "after": {"description": "retrained with contractions expanded", "metrics": after[0], "examples": after[1]},
    }
    path = ROOT / "results" / "lightgbm_cleaning_change.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name in ("before", "after"):
        m = out[name]["metrics"]
        print(f"{name:7} accuracy {m['accuracy']:.4f}  macro F1 {m['macro_f1']:.4f}  recall negative {m['recall_negative']:.4f}")
        print("        ", out[name]["examples"])


if __name__ == "__main__":
    main()
