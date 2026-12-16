"""Extra analysis of results/comparison_predictions.csv. It doesn't run any model.

    python -m scripts.analyse_comparison

Writes results/comparison_extra.json:
  - paired 95% bootstrap intervals for the fine-tuned model against the
    Cardiff model it started from, and for 8-bit ONNX against full size
  - how many of the best model's mistakes are on comments where your label
    and the dataset's label disagree (a sign the comment is ambiguous)
"""
from scripts.compare_models import bootstrap  # first: it imports onnxruntime before pandas (see there)  # isort: skip

import json

import numpy as np
import pandas as pd
from src.utils import ROOT

RESULTS = ROOT / "results"


def interval(preds, y, model, baseline):
    ci = bootstrap(y, {baseline: preds[baseline], model: preds[model]}, baseline=baseline)[model]
    return ci["macro_f1_vs_baseline"]


def recall_difference(preds, y, model, baseline, label=0, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        mask = y[idx] == label
        diffs.append((preds[model][idx][mask] == label).mean() - (preds[baseline][idx][mask] == label).mean())
    return [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)]


def main():
    df = pd.read_csv(RESULTS / "comparison_predictions.csv")
    comparison = json.loads((RESULTS / "comparison.json").read_text())
    y = df["label"].to_numpy()
    preds = {m: df[m].to_numpy() for m in comparison["models"]}
    m = comparison["models"]

    best = comparison["best_model"]
    wrong = df[preds[best] != y]
    out = {
        "finetuned_vs_cardiff_base": {
            "macro_f1_difference": round(m["finetuned"]["metrics"]["macro_f1"] - m["cardiff_base"]["metrics"]["macro_f1"], 4),
            "macro_f1_difference_ci95": interval(preds, y, "finetuned", "cardiff_base"),
            "negative_recall_difference": round(m["finetuned"]["metrics"]["recall_negative"]
                                                - m["cardiff_base"]["metrics"]["recall_negative"], 4),
            "negative_recall_difference_ci95": recall_difference(preds, y, "finetuned", "cardiff_base"),
        },
        "int8_vs_finetuned": {
            "macro_f1_difference": comparison["int8_minus_full_macro_f1"],
            "macro_f1_difference_ci95": interval(preds, y, "finetuned_int8_onnx", "finetuned"),
        },
        "best_model_errors": {
            "model": best,
            "errors": int(len(wrong)),
            "errors_where_your_label_and_dataset_label_disagree": int((wrong["label"] != wrong["dataset_label"]).sum()),
            "share_of_all_comments_where_labels_disagree": round(float((df["label"] != df["dataset_label"]).mean()), 4),
        },
    }
    (RESULTS / "comparison_extra.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
