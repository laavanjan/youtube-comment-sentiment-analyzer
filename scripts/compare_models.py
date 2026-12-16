"""Compare the four models on the 500 hand-labelled comments. Run this once, at the end.

    python -m scripts.compare_models

Models:
  1. LightGBM + TF-IDF, with its own text cleaning (the current app)
  2. cardiffnlp/twitter-roberta-base-sentiment-latest, not fine-tuned
  3. The fine-tuned model (PyTorch)            models/roberta_finetuned/
  4. The fine-tuned model in 8-bit ONNX        models/onnx/model_int8.onnx

Folders 3 and 4 come from Google Drive (MyDrive/yt_sentiment/model/).
Inference runs on the CPU with 2 threads, like the planned 2-core server.

Writes results/comparison.json, results/comparison.md, results/comparison_predictions.csv
and results/comparison_errors.csv. Refuses to run again unless --force is given,
because the test set should be used once.
"""
# onnxruntime must be imported before pandas on Windows: pyarrow (loaded by pandas) bundles an
# older msvcp140.dll, and onnxruntime crashes with an access violation if that one loads first.
import onnxruntime  # noqa: F401  isort: skip

import argparse
import json
import pickle
import platform
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.model.metrics import classification_metrics
from src.text_cleaning import clean_comment
from src.utils import ROOT
from src.youtube_data import LABEL_NAMES

HUMAN_TEST = ROOT / "data" / "human_test" / "human_test.csv"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
BASE_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
THREADS = 2
BATCH_SIZE = 32
MAX_LENGTH = 128
N_BOOTSTRAP = 2000
SEED = 42


# ---------- models: each predict function takes a list of texts and returns labels 0/1/2 ----------

def lightgbm_model():
    with open(ROOT / "lgbm_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(ROOT / "tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    def predict(texts):
        app_labels = model.predict(vectorizer.transform([clean_comment(t) for t in texts]))
        return np.asarray(app_labels, dtype=int) + 1  # -1/0/1 -> 0/1/2

    size = (ROOT / "lgbm_model.pkl").stat().st_size + (ROOT / "tfidf_vectorizer.pkl").stat().st_size
    return predict, size


def batches_by_length(texts):
    """Batches of 32, shortest first, as the API will do. Yields (indices, texts)."""
    order = np.argsort([len(t) for t in texts], kind="stable")
    for i in range(0, len(texts), BATCH_SIZE):
        idx = order[i:i + BATCH_SIZE]
        yield idx, [texts[j] for j in idx]


def pytorch_model(path_or_name):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(THREADS)
    tokenizer = AutoTokenizer.from_pretrained(path_or_name)
    model = AutoModelForSequenceClassification.from_pretrained(path_or_name).eval()
    assert [model.config.id2label[i].lower() for i in range(3)] == LABEL_NAMES, model.config.id2label

    def predict(texts):
        preds = np.empty(len(texts), dtype=int)
        with torch.inference_mode():
            for idx, chunk in batches_by_length(texts):
                enc = tokenizer(chunk, truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt")
                preds[idx] = model(**enc).logits.argmax(-1).numpy()
        return preds

    size = sum(p.numel() * p.element_size() for p in model.parameters())
    return predict, size


def onnx_model(folder):
    import onnxruntime as ort
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(folder))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = THREADS
    opts.inter_op_num_threads = 1
    path = folder / "model_int8.onnx"
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def predict(texts):
        preds = np.empty(len(texts), dtype=int)
        for idx, chunk in batches_by_length(texts):
            enc = tokenizer(chunk, truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="np")
            logits = session.run(["logits"], {"input_ids": enc["input_ids"].astype(np.int64),
                                              "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
            preds[idx] = logits.argmax(-1)
        return preds

    return predict, path.stat().st_size


# ---------- measuring ----------

def timed_predictions(predict, texts, runs=3):
    predict(texts[:BATCH_SIZE])  # warm-up
    times, preds = [], None
    for _ in range(runs):
        t0 = time.perf_counter()
        preds = predict(texts)
        times.append(time.perf_counter() - t0)
    return preds, float(np.median(times))


def metrics(y_true, y_pred) -> dict:
    return classification_metrics(np.asarray(y_true) - 1, np.asarray(y_pred) - 1)  # app labels -1/0/1


def bootstrap(y_true, preds_by_model, baseline):
    """95% percentile intervals for each model, and for its macro F1 gain over the baseline.
    The same resampled comments are used for every model, so the differences are paired."""
    rng = np.random.default_rng(SEED)
    n = len(y_true)
    stats = {m: {"accuracy": [], "macro_f1": [], "recall_negative": [], "macro_f1_vs_baseline": []} for m in preds_by_model}
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        y = y_true[idx]
        base_f1 = f1_score(y, preds_by_model[baseline][idx], labels=[0, 1, 2], average="macro", zero_division=0)
        for m, p in preds_by_model.items():
            pm = p[idx]
            f1 = f1_score(y, pm, labels=[0, 1, 2], average="macro", zero_division=0)
            neg = y == 0
            stats[m]["accuracy"].append((pm == y).mean())
            stats[m]["macro_f1"].append(f1)
            stats[m]["recall_negative"].append((pm[neg] == 0).mean() if neg.any() else np.nan)
            stats[m]["macro_f1_vs_baseline"].append(f1 - base_f1)
    return {m: {k: [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]
                for k, v in s.items()} for m, s in stats.items()}


# ---------- report ----------

def write_markdown(out, errors):
    names = out["models"]
    lines = [
        "# Model comparison on the human test set",
        "",
        f"{out['n']} YouTube comments from the test split, labelled by hand (`data/human_test/human_test.csv`). "
        f"Generated by `scripts/compare_models.py`; the numbers below come from `results/comparison.json`.",
        "",
        "Square brackets are 95% bootstrap confidence intervals "
        f"({N_BOOTSTRAP} resamples). With 500 comments they are wide, so small gaps may be chance.",
        "",
        "| Model | Accuracy | Macro F1 | Negative recall | Neutral recall | Positive recall | Size (MB) | 500 comments (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, m in names.items():
        r, ci = m["metrics"], m["ci95"]
        lines.append(
            f"| {m['label']} | {r['accuracy']:.3f} [{ci['accuracy'][0]:.3f}–{ci['accuracy'][1]:.3f}] "
            f"| {r['macro_f1']:.3f} [{ci['macro_f1'][0]:.3f}–{ci['macro_f1'][1]:.3f}] "
            f"| {r['recall_negative']:.3f} [{ci['recall_negative'][0]:.3f}–{ci['recall_negative'][1]:.3f}] "
            f"| {r['recall_neutral']:.3f} | {r['recall_positive']:.3f} "
            f"| {m['size_mb']:.1f} | {m['seconds_for_500']:.2f} |")
    lines += ["", "**Macro F1 gain over LightGBM** (paired bootstrap):", ""]
    for key, m in names.items():
        if key != "lightgbm":
            d, ci = m["macro_f1_gain_vs_lightgbm"], m["ci95"]["macro_f1_vs_baseline"]
            lines.append(f"- {m['label']}: {d:+.3f} [{ci[0]:+.3f} to {ci[1]:+.3f}]")
    lines += [
        "",
        f"8-bit ONNX vs full-size fine-tuned macro F1: {out['int8_minus_full_macro_f1']:+.4f} "
        f"(target: within ±0.01). They agree on {out['int8_agreement_with_full']:.1%} of comments.",
        "",
        "**Against the dataset's own labels** (same 500 comments, macro F1): "
        + ", ".join(f"{m['label']} {m['macro_f1_vs_dataset_labels']:.3f}" for m in names.values()),
        "",
        "## Confusion matrices",
        "",
        "Rows are your label, columns the model's prediction (negative, neutral, positive).",
        "",
    ]
    for m in names.values():
        mat = m["metrics"]["confusion_matrix"]["matrix"]
        lines.append(f"- **{m['label']}**: " + " · ".join(str(row) for row in mat))
    lines += [
        "",
        f"## 20 comments the best model ({names[out['best_model']]['label']}) got wrong",
        "",
        f"A random sample (seed {SEED}) of its {out['best_model_errors']} mistakes. "
        "The patterns are discussed in `results/error_patterns.md`.",
        "",
        "| id | Comment | Your label | Predicted | Dataset label |",
        "|---|---|---|---|---|",
    ]
    for _, e in errors.iterrows():
        text = " ".join(str(e["text"]).split()).replace("|", "\\|")
        text = text if len(text) <= 160 else text[:157] + "..."
        lines.append(f"| {e['id']} | {text} | {LABEL_NAMES[e['label']]} | {LABEL_NAMES[e['pred']]} "
                     f"| {LABEL_NAMES[e['dataset_label']]} |")
    lines += ["", f"Environment: {out['environment']}", ""]
    (RESULTS / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="run again even though results exist")
    args = parser.parse_args()
    if (RESULTS / "comparison.json").exists() and not args.force:
        sys.exit("results/comparison.json already exists. The test set should be used once; pass --force to rerun.")
    for path in (HUMAN_TEST, MODELS / "roberta_finetuned", MODELS / "onnx" / "model_int8.onnx"):
        if not path.exists():
            sys.exit(f"Missing {path.relative_to(ROOT)}. See the docstring at the top of this script.")

    test = pd.read_csv(HUMAN_TEST, dtype={"text": str}, keep_default_na=False)
    texts, y = test["text"].tolist(), test["label"].to_numpy()

    specs = {
        "lightgbm": ("LightGBM + TF-IDF", lambda: lightgbm_model()),
        "cardiff_base": ("Cardiff RoBERTa, not fine-tuned", lambda: pytorch_model(BASE_MODEL)),
        "finetuned": ("Fine-tuned RoBERTa", lambda: pytorch_model(str(MODELS / "roberta_finetuned"))),
        "finetuned_int8_onnx": ("Fine-tuned RoBERTa, 8-bit ONNX", lambda: onnx_model(MODELS / "onnx")),
    }
    preds, results = {}, {}
    for key, (label, load) in specs.items():
        print(f"Running {label}...", flush=True)
        predict, size = load()
        p, seconds = timed_predictions(predict, texts)
        preds[key] = p
        results[key] = {"label": label, "size_mb": round(size / 1e6, 1), "seconds_for_500": round(seconds, 2),
                        "metrics": metrics(y, p),
                        "macro_f1_vs_dataset_labels": round(float(f1_score(test["dataset_label"], p, labels=[0, 1, 2],
                                                                           average="macro")), 4)}
        print(f"  macro F1 {results[key]['metrics']['macro_f1']:.4f}, {seconds:.2f} s", flush=True)

    ci = bootstrap(y, preds, baseline="lightgbm")
    for key in results:
        results[key]["ci95"] = ci[key]
        results[key]["macro_f1_gain_vs_lightgbm"] = round(
            results[key]["metrics"]["macro_f1"] - results["lightgbm"]["metrics"]["macro_f1"], 4)

    best = max(results, key=lambda k: results[k]["metrics"]["macro_f1"])
    wrong = test.assign(pred=preds[best]).loc[lambda d: d["pred"] != d["label"]]
    errors = wrong.sample(min(20, len(wrong)), random_state=SEED).sort_values("id")

    import onnxruntime, sklearn, torch, transformers
    out = {
        "test_set": "data/human_test/human_test.csv (hand labels)",
        "n": int(len(test)),
        "models": results,
        "best_model": best,
        "best_model_errors": int(len(wrong)),
        "int8_minus_full_macro_f1": round(results["finetuned_int8_onnx"]["metrics"]["macro_f1"]
                                          - results["finetuned"]["metrics"]["macro_f1"], 4),
        "int8_agreement_with_full": round(float((preds["finetuned_int8_onnx"] == preds["finetuned"]).mean()), 4),
        "settings": {"threads": THREADS, "batch_size": BATCH_SIZE, "max_length": MAX_LENGTH,
                     "bootstrap_resamples": N_BOOTSTRAP, "seed": SEED, "timing": "median of 3 runs after a warm-up"},
        "environment": f"{platform.processor() or platform.machine()}, {platform.system()} {platform.release()}, "
                       f"Python {platform.python_version()}, torch {torch.__version__}, "
                       f"transformers {transformers.__version__}, onnxruntime {onnxruntime.__version__}, "
                       f"scikit-learn {sklearn.__version__}",
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "comparison.json").write_text(json.dumps(out, indent=2) + "\n")
    pd.DataFrame({"id": test["id"], "label": y, "dataset_label": test["dataset_label"], **preds}) \
        .to_csv(RESULTS / "comparison_predictions.csv", index=False, lineterminator="\n")
    errors.to_csv(RESULTS / "comparison_errors.csv", index=False, lineterminator="\n")
    write_markdown(out, errors)
    print((RESULTS / "comparison.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
