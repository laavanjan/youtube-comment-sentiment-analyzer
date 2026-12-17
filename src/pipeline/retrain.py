"""Steps 4-8: retrain when there are enough new labels, compare, and promote if better.

    python -m scripts.prepare_youtube_data          # builds data/youtube/{train,val,test}.csv
    python -m src.pipeline.retrain [--force] [--no-promote]

Runs on CPU (GitHub Actions). It trains when there are at least 1,000 new labels, or at least 200
and the last run was 28 or more days ago. --force trains with whatever labels exist.

Training starts from the live model's full-precision weights and sees the new labels mixed with
3 times as many comments from the dataset's train split (balanced by class), so it doesn't forget
what it knew. The new model is exported to 8-bit ONNX exactly as in notebook 9, then compared with
the live model (evaluate.py). A promoted model is uploaded as a new version and made champion;
a rejected one is only recorded in models/runs/.
"""
import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline import champion, evaluate
from src.pipeline.store import Store, sha256_file, utc_now
from src.youtube_data import DATASET, DATASET_REVISION, LABEL_NAMES, dedup_key

log = logging.getLogger("pipeline.retrain")
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "youtube"
FULL_LABELS, MIN_LABELS, MAX_DAYS, FORCE_MIN = 1000, 200, 28, 20
REPLAY_RATIO = 3
CFG = {"learning_rate": 1e-5, "batch_size": 16, "epochs": 1, "max_length": 128, "weight_decay": 0.01,
       "warmup_fraction": 0.1, "label_smoothing": 0.1, "seed": 42}


def gather_labels(store, exclude_keys=()):
    """All of Gemini's labels still in the bucket, deduplicated, minus anything in exclude_keys
    (the test split). Returns (DataFrame text/label, list of the files used)."""
    exclude, seen, rows, files = set(exclude_keys), set(), [], []
    for key in store.list_keys("labels/"):
        data = store.get_bytes(key)
        lines = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
        files.append({"key": key, "sha256": hashlib.sha256(data).hexdigest(), "rows": len(lines)})
        for r in lines:
            k = dedup_key(r["text"])
            if k in seen or k in exclude or r.get("label") not in LABEL_NAMES:
                continue
            seen.add(k)
            rows.append({"text": r["text"], "label": LABEL_NAMES.index(r["label"])})
    return pd.DataFrame(rows, columns=["text", "label"]), files


def should_train(n_labels, last_run_at, now, force=False):
    if force:
        return n_labels >= FORCE_MIN, f"forced, {n_labels} labels (need {FORCE_MIN})"
    if n_labels >= FULL_LABELS:
        return True, f"{n_labels} new labels (at least {FULL_LABELS})"
    days = (now - last_run_at).days if last_run_at else None
    if n_labels >= MIN_LABELS and (days is None or days >= MAX_DAYS):
        return True, f"{n_labels} new labels and {days if days is not None else 'no'} days since the last run"
    return False, (f"too few new labels: {n_labels} (train at {FULL_LABELS}, or at {MIN_LABELS} after "
                   f"{MAX_DAYS} days; last run {days} days ago)")


def training_mix(new, train_split, seed, ratio=REPLAY_RATIO):
    """The new labels plus ratio times as many train-split comments, balanced by class."""
    per_class = math.ceil(len(new) * ratio / 3)
    replay = pd.concat([train_split[train_split["label"] == c].sample(per_class, random_state=seed)
                        for c in range(3)])
    mix = pd.concat([new[["text", "label"]], replay[["text", "label"]]], ignore_index=True)
    return mix.sample(frac=1, random_state=seed).reset_index(drop=True), len(replay)


def _batches(lengths, batch_size, rng):
    """Shuffled batches of similar-length comments (much less padding on CPU)."""
    order = rng.permutation(len(lengths))
    chunk = batch_size * 50
    batches = []
    for start in range(0, len(order), chunk):
        part = sorted(order[start:start + chunk], key=lambda i: lengths[i])
        batches += [part[i:i + batch_size] for i in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return batches


def fine_tune(start_dir, mix, out_dir, cfg=CFG):
    """Fine-tune the PyTorch model in start_dir on mix (text, label). Saves to out_dir."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(os.cpu_count() or 1)
    tokenizer = AutoTokenizer.from_pretrained(start_dir)
    model = AutoModelForSequenceClassification.from_pretrained(start_dir)
    model.train()
    texts, labels = list(mix["text"]), list(mix["label"])
    lengths = [len(ids) for ids in tokenizer(texts, truncation=True, max_length=cfg["max_length"])["input_ids"]]
    rng = np.random.default_rng(cfg["seed"])
    steps = math.ceil(len(texts) / cfg["batch_size"]) * cfg["epochs"]
    no_decay = ("bias", "LayerNorm.weight")
    groups = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
               "weight_decay": cfg["weight_decay"]},
              {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
               "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=cfg["learning_rate"])
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * cfg["warmup_fraction"]), steps)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    step, losses = 0, []
    for _ in range(cfg["epochs"]):
        for batch in _batches(lengths, cfg["batch_size"], rng):
            enc = tokenizer([texts[i] for i in batch], truncation=True, max_length=cfg["max_length"],
                            padding=True, return_tensors="pt")
            loss = loss_fn(model(**enc).logits, torch.tensor([labels[i] for i in batch]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            losses.append(loss.item())
            if step % 50 == 0 or step == steps:
                log.info("step %d/%d, loss %.4f", step, steps, float(np.mean(losses[-50:])))
    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    return {"steps": step, "final_loss": round(float(np.mean(losses[-50:])), 4)}


def export_int8(pytorch_dir, out_dir, tokenizer_json):
    """8-bit ONNX, exactly as notebook 9 exported the first model."""
    import onnx
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    class LogitsOnly(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(pytorch_dir)
    model = AutoModelForSequenceClassification.from_pretrained(pytorch_dir, attn_implementation="eager").eval()
    dummy = tokenizer(["an example", "a second, slightly longer example comment"], padding=True, return_tensors="pt")
    fp32 = out_dir / "model_fp32.onnx"
    kwargs = dict(input_names=["input_ids", "attention_mask"], output_names=["logits"],
                  dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                "logits": {0: "batch"}}, opset_version=17)
    with torch.no_grad():
        inputs = (dummy["input_ids"], dummy["attention_mask"])
        try:
            torch.onnx.export(LogitsOnly(model), inputs, str(fp32), dynamo=False, **kwargs)
        except TypeError:  # older torch without the dynamo argument
            torch.onnx.export(LogitsOnly(model), inputs, str(fp32), **kwargs)
    onnx.checker.check_model(str(fp32))
    quantize_dynamic(str(fp32), str(out_dir / "model_int8.onnx"), weight_type=QuantType.QInt8)
    onnx.checker.check_model(str(out_dir / "model_int8.onnx"))
    for extra in out_dir.glob("model_fp32.onnx*"):
        extra.unlink()
    shutil.copy(tokenizer_json, out_dir / "tokenizer.json")  # same tokenizer as the live model
    return out_dir


def compare(live_dir, candidate_dir, test):
    """Score both 8-bit models on the test split and time them on the same 500 comments."""
    from src.onnx_sentiment import OnnxSentimentModel

    texts, labels = list(test["text"]), list(test["label"])
    sample = texts[:500]
    out = {}
    for name, d in (("live", live_dir), ("candidate", candidate_dir)):
        model = OnnxSentimentModel(d)
        out[name] = {**evaluate.scores(model, texts, labels), "seconds_500": evaluate.seconds_for(model, sample)}
    out["candidate"]["api_ok"] = evaluate.api_check(candidate_dir)
    return out


def summary_markdown(report):
    lines = [f"## Retraining run {report['run']}", "", f"**Decision:** {report['decision']}", ""]
    if "checks" in report:
        lines += ["| Rule | New model | Live model | Passed |", "|---|---|---|---|"]
        lines += [f"| {c['rule']} | {c['candidate']} | {c['live']} | {'yes' if c['passed'] else 'no'} |"
                  for c in report["checks"]]
    lines += ["", "```json", json.dumps({k: v for k, v in report.items() if k != "checks"}, indent=2), "```"]
    return "\n".join(lines)


def run(store, force=False, promote=True, work=None, lambda_client=None, train=fine_tune, export=export_int8):
    now = utc_now()
    version = now.strftime("%Y%m%d-%H%M")
    report = {"run": version, "started_at": now.isoformat(timespec="seconds")}
    pointer = champion.read_pointer(store)
    live = pointer["version"]
    report["live_version"] = live
    test = pd.read_csv(DATA_DIR / "test.csv")
    new, files = gather_labels(store, exclude_keys=set(test["text"].map(dedup_key)))
    last = store.get_json("models/runs/last.json")
    last_at = pd.Timestamp(last["started_at"]).to_pydatetime() if last else None
    go, why = should_train(len(new), last_at, now, force)
    report.update({"new_labels": len(new), "reason": why})
    if not go:
        report["decision"] = f"not trained: {why}"
        return report

    work = Path(work or tempfile.mkdtemp(prefix="retrain-"))
    live_dir = champion.download_version(store, live, work / "live", pytorch=True)
    train_split = pd.read_csv(DATA_DIR / "train.csv")
    seed = int(now.strftime("%Y%m%d%H%M")) % (2 ** 31)
    mix, n_replay = training_mix(new, train_split, seed)
    report["training"] = train(live_dir / "pytorch", mix, work / "candidate" / "pytorch")
    export(work / "candidate" / "pytorch", work / "candidate", live_dir / "tokenizer.json")
    results = compare(live_dir, work / "candidate", test)
    passed, checks = evaluate.decide(results["candidate"], results["live"])
    report.update({"results": results, "checks": checks})
    training_data = {"dataset": DATASET, "dataset_revision": DATASET_REVISION, "replay_seed": seed,
                     "replay_rows": n_replay, "new_labels": len(new), "label_files": files,
                     "config": CFG, "parent": live}
    if passed and promote:
        champion.upload_version(store, version, work / "candidate", work / "candidate" / "pytorch", parent=live,
                                extra={"results": results, "training_data": training_data})
        champion.set_champion(store, version, f"retrained: {why}", lambda_client)
        report["decision"] = f"promoted {version} (was {live})"
    elif passed:
        report["decision"] = "passed every rule, but --no-promote was given"
    else:
        report["decision"] = "kept the live model: " + "; ".join(c["rule"] for c in checks if not c["passed"])
    store.put_json(f"models/runs/{version}.json", {**report, "training_data": training_data})
    store.put_json("models/runs/last.json", {"started_at": report["started_at"], "run": version,
                                             "decision": report["decision"]})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help=f"train with any number of labels (at least {FORCE_MIN})")
    parser.add_argument("--no-promote", action="store_true", help="compare only; never change the live model")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report = run(Store(), force=args.force, promote=not args.no_promote)
    text = summary_markdown(report)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
