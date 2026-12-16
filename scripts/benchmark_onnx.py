"""Time and score ONNX models on the validation split (never the human test set).

    python -m scripts.benchmark_onnx models/onnx models/onnx_serving

Speed: median of 3 runs over the first 500 validation comments, 2 threads, batches of 32
sorted by length. Accuracy: macro F1 on all 5,000 validation comments. Writes
results/onnx_benchmark.json.
"""
import onnxruntime as ort  # before pandas (Windows DLL clash)  # isort: skip

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from tokenizers import Tokenizer

from src.utils import ROOT

THREADS, BATCH_SIZE, MAX_LENGTH = 2, 32, 128


def load(folder: Path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = THREADS
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(folder / "model_int8.onnx"), opts, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.enable_truncation(MAX_LENGTH)
    tok.enable_padding(pad_id=tok.token_to_id("<pad>"), pad_token="<pad>")

    def predict(texts):
        order = np.argsort([len(t) for t in texts], kind="stable")
        preds = np.empty(len(texts), dtype=np.int64)
        for i in range(0, len(texts), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            enc = tok.encode_batch([texts[j] for j in idx])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            preds[idx] = session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0].argmax(-1)
        return preds

    return predict


def main():
    val = pd.read_csv(ROOT / "data" / "youtube" / "val.csv", keep_default_na=False)
    texts, y = val["text"].tolist(), val["label"].to_numpy()
    out = {"cpu": platform.processor(), "threads": THREADS, "models": {}}
    preds = {}
    for folder in map(Path, sys.argv[1:]):
        predict = load(ROOT / folder)
        predict(texts[:BATCH_SIZE])
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            predict(texts[:500])
            times.append(time.perf_counter() - t0)
        p = predict(texts)
        preds[str(folder)] = p
        out["models"][str(folder)] = {
            "seconds_for_500_val_comments": round(float(np.median(times)), 2),
            "val_macro_f1": round(float(f1_score(y, p, average="macro")), 4),
            "size_mb": round((ROOT / folder / "model_int8.onnx").stat().st_size / 1e6, 1),
        }
        print(folder, out["models"][str(folder)], flush=True)
    keys = list(preds)
    if len(keys) == 2:
        out["agreement_between_models"] = round(float((preds[keys[0]] == preds[keys[1]]).mean()), 4)
    (ROOT / "results" / "onnx_benchmark.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
