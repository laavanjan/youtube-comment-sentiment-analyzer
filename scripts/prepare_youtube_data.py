"""Build the YouTube train, validation and test splits, and the file to hand-label.

Run from the repo root:  python -m scripts.prepare_youtube_data

Writes:
  data/youtube/train.csv, val.csv, test.csv   (not in Git; rebuild with this script)
  results/data_report.json                     row and class counts
  data/human_test/to_label.csv                 500 test comments with an empty label column
  data/human_test/key.csv                      links each id to its CommentID (no labels)

The rules live in src/youtube_data.py and match notebook 9, so the notebook
trains on exactly these train and validation rows. If the human test files
already exist, they are checked against the new ones and never overwritten.
"""
import json
import sys

import pandas as pd
from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm

from src.utils import ROOT
from src.youtube_data import (DATASET, DATASET_FILE, DATASET_REVISION, LABEL2ID, LABEL_NAMES, SEED,
                              clean_and_split, keep_language, sample_split)

OUT_DIR = ROOT / "data" / "youtube"
HUMAN_DIR = ROOT / "data" / "human_test"
REPORT_PATH = ROOT / "results" / "data_report.json"
HUMAN_PER_CLASS = {"Negative": 167, "Neutral": 167, "Positive": 166}  # 500 in total


def build_human_sample(test: pd.DataFrame):
    """500 test comments, balanced across the dataset's labels, in random order."""
    picked = pd.concat([test[test["Sentiment"] == lab].sample(n, random_state=SEED)
                        for lab, n in HUMAN_PER_CLASS.items()])
    picked = picked.sample(frac=1, random_state=SEED).reset_index(drop=True)
    ids = range(1, len(picked) + 1)
    to_label = pd.DataFrame({"id": ids, "text": picked["text"], "label": ""})
    key = pd.DataFrame({"id": ids, "CommentID": picked["CommentID"]})
    return to_label, key


def write_human_files(to_label: pd.DataFrame, key: pd.DataFrame):
    HUMAN_DIR.mkdir(parents=True, exist_ok=True)
    key_path, label_path = HUMAN_DIR / "key.csv", HUMAN_DIR / "to_label.csv"
    if key_path.exists():
        old = pd.read_csv(key_path, dtype={"CommentID": str})
        if not old.equals(key):
            sys.exit(f"{key_path} already exists and differs from the new sample. "
                     "Labelling work may depend on it, so nothing was overwritten.")
        print("Human test files already exist and match. Left them unchanged.")
        return
    to_label.to_csv(label_path, index=False, encoding="utf-8-sig", lineterminator="\n")  # BOM so Excel shows emoji
    key.to_csv(key_path, index=False, lineterminator="\n")
    print(f"Wrote {len(to_label)} comments to {label_path}")


def main():
    csv_path = hf_hub_download(DATASET, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION)
    df = pd.read_csv(csv_path, usecols=["CommentID", "VideoID", "CommentText", "Sentiment"],
                     dtype=str, keep_default_na=False)
    report = {"dataset": DATASET, "revision": DATASET_REVISION, "rows_raw": len(df)}
    df = clean_and_split(df, report)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report["rows_dropped_as_not_english"] = {}
    report["pool_class_counts"] = {}
    splits = {}
    for split in ("train", "val", "test"):
        pool = df[df["split"] == split]
        tqdm.pandas(desc=f"language check ({split})")
        keep = pool["text"].progress_map(keep_language)
        pool = pool[keep]
        report["rows_dropped_as_not_english"][split] = int((~keep).sum())
        report["pool_class_counts"][split] = pool["Sentiment"].value_counts().to_dict()

        out = sample_split(pool, split)
        out["label"] = out["Sentiment"].map(LABEL2ID).astype(int)
        out = out[["CommentID", "VideoID", "text", "label", "Sentiment"]]
        out.to_csv(OUT_DIR / f"{split}.csv", index=False, lineterminator="\n")
        splits[split] = out

    videos = {name: set(s["VideoID"]) for name, s in splits.items()}
    assert not (videos["train"] & videos["val"] or videos["train"] & videos["test"] or videos["val"] & videos["test"]), \
        "A video appears in more than one split"

    report["rows"] = {name: len(s) for name, s in splits.items()}
    report["videos"] = {name: len(v) for name, v in videos.items()}
    report["class_counts"] = {name: {LABEL_NAMES[k]: int(v) for k, v in s["label"].value_counts().sort_index().items()}
                              for name, s in splits.items()}

    to_label, key = build_human_sample(splits["test"])
    report["human_test_dataset_label_counts"] = {
        LABEL_NAMES[LABEL2ID[k]]: int(v) for k, v in
        splits["test"].set_index("CommentID").loc[key["CommentID"], "Sentiment"].value_counts().items()}
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    write_human_files(to_label, key)


if __name__ == "__main__":
    main()
