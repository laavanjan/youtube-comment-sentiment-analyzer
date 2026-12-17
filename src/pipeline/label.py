"""Step 2: label the new comments the live model is least sure about, with Gemini.

    python -m src.pipeline.label [--n 300] [--batch 25]

For every comments/ file without a labels/ file yet: check the comments (datacheck.py), score
them with the live model, and send the N least certain to Gemini. Answers with "low" confidence
are left out. Only Gemini's labels are used for training. Usernames were never collected, and
@mentions are replaced by @user before anything is sent.
"""
import argparse
import logging
import os
import tempfile
import time

import numpy as np

from src.pipeline import champion, gemini
from src.pipeline.datacheck import check
from src.pipeline.store import Store, get_secret, utc_now
from src.youtube_data import LABEL_NAMES, dedup_key

log = logging.getLogger("pipeline.label")
# Gemini 3.5 Flash Lite's free tier allows 15 requests a minute; one every 5 s stays at 12 at most,
# however many comment files a run has to catch up on.
SECONDS_BETWEEN_REQUESTS = 5


def unlabelled_comment_keys(store):
    done = {k.replace("labels/", "comments/", 1) for k in store.list_keys("labels/")}
    return [k for k in store.list_keys("comments/") if k not in done]


def seen_texts(store):
    """Dedup keys of every comment already labelled (the bucket keeps 29 days of them)."""
    return {dedup_key(r["text"]) for k in store.list_keys("labels/") for r in store.get_jsonl(k)}


def least_certain(model, rows, n):
    """The n rows the model is least sure about (lowest top probability), with its guess."""
    if not rows:
        return []
    probs = model.predict_proba([r["text"] for r in rows])
    order = np.argsort(probs.max(axis=1), kind="stable")[:n]
    return [{**rows[i], "model_label": LABEL_NAMES[int(probs[i].argmax())],
             "model_prob": round(float(probs[i].max()), 4)} for i in order]


def label_file(store, key, model, api_key, n=300, batch=25, gemini_model=gemini.MODEL, labeller=None,
               pause=SECONDS_BETWEEN_REQUESTS, clock=time.monotonic, sleep=time.sleep):
    """Label one comments/ file. Always writes its labels/ file (empty if nothing was kept), so
    it isn't processed twice. Returns a report."""
    labeller = labeller or gemini.label_batch
    rows, report = check(store.get_jsonl(key), seen=seen_texts(store))
    chosen = least_certain(model, rows, n)
    labelled, now = [], utc_now().isoformat(timespec="seconds")
    for start in range(0, len(chosen), batch):
        part = chosen[start:start + batch]
        _wait_for_turn(pause, clock, sleep)
        answers = labeller([{"id": i, "text": r["text"]} for i, r in enumerate(part)], api_key, gemini_model)
        for i, r in enumerate(part):
            label, confidence = answers.get(i, (None, None))
            if label and confidence != "low":
                labelled.append({"text": r["text"], "label": label, "confidence": confidence,
                                 "model_label": r["model_label"], "model_prob": r["model_prob"],
                                 "video_id": r.get("video_id"), "agent": gemini_model, "labelled_at": now})
    store.put_jsonl(key.replace("comments/", "labels/", 1), labelled)
    agree = sum(r["label"] == r["model_label"] for r in labelled)
    report.update({"sent_to_agent": len(chosen), "labels_kept": len(labelled),
                   "agent_agrees_with_model": agree})
    return report


_last_request = [None]


def _wait_for_turn(pause, clock, sleep):
    """Keep at least `pause` seconds between Gemini requests, across files in the same run."""
    if _last_request[0] is not None:
        wait = pause - (clock() - _last_request[0])
        if wait > 0:
            sleep(wait)
    _last_request[0] = clock()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=300, help="comments per file to send to Gemini")
    parser.add_argument("--batch", type=int, default=25, help="comments per Gemini request")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    store = Store()
    keys = unlabelled_comment_keys(store)
    if not keys:
        log.info("No new comments to label.")
        return
    from src.onnx_sentiment import OnnxSentimentModel

    pointer = champion.read_pointer(store)
    model_dir = champion.download_version(store, pointer["version"], tempfile.mkdtemp(prefix="champion-"))
    model = OnnxSentimentModel(model_dir, threads=int(os.environ.get("ONNX_THREADS", "0")))
    api_key = get_secret("GEMINI_API_KEY", "/yt-sentiment/gemini-api-key")
    for key in keys:
        log.info("%s: %s", key, label_file(store, key, model, api_key, args.n, args.batch))


if __name__ == "__main__":
    main()
