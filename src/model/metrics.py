"""Metrics saved to results/. Labels are the app's: -1 negative, 0 neutral, 1 positive."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

LABELS = [-1, 0, 1]
NAMES = ["negative", "neutral", "positive"]


def classification_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    recall = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)), 4),
        **{f"recall_{name}": round(float(r), 4) for name, r in zip(NAMES, recall)},
        "confusion_matrix": {
            "rows_true_cols_pred": NAMES,
            "matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        },
    }
