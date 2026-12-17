"""Steps 6 and 7: compare a new model with the live one, and decide whether to promote it.

Both 8-bit ONNX models are scored on the public dataset's test split (data/youtube/test.csv,
never trained on). The hand-labelled set is not used here: it was used once, in Phase 3.

Promotion rules (all must pass):
- macro F1 at least 1 point higher than the live model
- recall on negative comments no lower than the live model's
- speed: no more than 10% slower than the live model on 500 comments, on the same machine
  (the plan's "under 5 s on the live server" can't hold on Lambda, where the live model
  itself takes about 11 s)
- API test: the API loads the new model and answers /predict with valid labels
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score

MIN_F1_GAIN = 0.01
MAX_SLOWDOWN = 1.10


def scores(model, texts, labels):
    """labels: model labels 0/1/2. The model returns app labels -1/0/1."""
    pred = np.asarray(model.predict(list(texts))) + 1
    y = np.asarray(labels)
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"macro_f1": round(float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y, pred)), 4),
            "recall_negative": round(float(rec[0]), 4), "recall_neutral": round(float(rec[1]), 4),
            "recall_positive": round(float(rec[2]), 4), "n": int(len(y))}


def seconds_for(model, texts, repeats=3):
    """Median time for the model to label texts (after one warm-up run)."""
    model.predict(list(texts[:32]))
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict(list(texts))
        times.append(time.perf_counter() - start)
    return round(float(np.median(times)), 3)


def api_check(model_dir):
    """Start the real API code on the new model in a separate process and call /predict."""
    code = (
        "import json, sys\n"
        "from flask_api.main import app, sentiment_model\n"
        "client = app.test_client()\n"
        "r = client.post('/predict', json={'comments': ['I love this', 'This is awful', 'What camera is this?']})\n"
        "body = r.get_json()\n"
        "ok = r.status_code == 200 and len(body) == 3 and all(p['sentiment'] in (-1, 0, 1) for p in body)\n"
        "print(json.dumps({'ok': ok, 'model': sentiment_model.info}))\n"
    )
    env = {**os.environ, "SENTIMENT_BACKEND": "onnx", "ONNX_MODEL_DIR": str(model_dir), "CHAMPION_URI": "",
           "YOUTUBE_API_KEY": ""}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    try:
        return json.loads(result.stdout.strip().splitlines()[-1])["ok"]
    except (IndexError, ValueError, KeyError):
        return False


def decide(candidate, live):
    """candidate and live: dicts with macro_f1, recall_negative, seconds_500, api_ok.
    Returns (promote, checks) where checks lists each rule with its result."""
    checks = [
        {"rule": f"macro F1 at least {MIN_F1_GAIN:.2f} higher", "candidate": candidate["macro_f1"],
         "live": live["macro_f1"], "passed": candidate["macro_f1"] >= live["macro_f1"] + MIN_F1_GAIN - 1e-9},
        {"rule": "negative recall no lower", "candidate": candidate["recall_negative"],
         "live": live["recall_negative"], "passed": candidate["recall_negative"] >= live["recall_negative"] - 1e-9},
        {"rule": f"at most {MAX_SLOWDOWN - 1:.0%} slower on 500 comments", "candidate": candidate["seconds_500"],
         "live": live["seconds_500"], "passed": candidate["seconds_500"] <= live["seconds_500"] * MAX_SLOWDOWN},
        {"rule": "API loads it and returns valid labels", "candidate": candidate["api_ok"], "live": None,
         "passed": bool(candidate["api_ok"])},
    ]
    return all(c["passed"] for c in checks), checks
