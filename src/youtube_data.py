"""Rules for preparing the YouTube comment dataset.

notebooks/9_finetune_roberta.ipynb (section 3) has its own copy of these rules,
because Colab can't import from this repo. tests/test_youtube_data.py fails if
the two copies ever differ, so the notebook's train and validation splits are
always the same as the ones built here, and the test split stays unseen.

Labels: 0 negative, 1 neutral, 2 positive (the app uses -1, 0, 1).
"""
import hashlib
import re
import unicodedata

import pandas as pd
from py3langid.langid import LanguageIdentifier, MODEL_FILE

DATASET = "AmaanP314/youtube-comment-sentiment"
DATASET_FILE = "youtube-comments-sentiment.csv"
DATASET_REVISION = "b054fa954ad38b02054aa43be94cdcd3a425b1ea"
SEED = 42
N_TRAIN_PER_CLASS = 20_000
N_VAL = 5_000
N_TEST = 5_000
LABEL2ID = {"Negative": 0, "Neutral": 1, "Positive": 2}
LABEL_NAMES = ["negative", "neutral", "positive"]

HANDLE_RE = re.compile(r"(?<!\S)@\S+")
URL_RE = re.compile(r"(?<!\S)http\S*")
LANG_ID = LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)


def preprocess(text: str) -> str:
    """The only cleaning the model sees (same as the Cardiff model card)."""
    text = HANDLE_RE.sub("@user", text)
    return URL_RE.sub("http", text).strip()


def strip_handles_and_links(text: str) -> str:
    return URL_RE.sub(" ", HANDLE_RE.sub(" ", text)).strip()


def dedup_key(text: str) -> str:
    return " ".join(text.lower().split())


def split_of(video_id: str) -> str:
    bucket = int(hashlib.md5(f"yt-split-v1:{video_id}".encode("utf-8")).hexdigest(), 16) % 100
    if bucket < 10:
        return "test"
    if bucket < 20:
        return "val"
    return "train"


def _is_latin(ch: str) -> bool:
    return ch.isascii() or "LATIN" in unicodedata.name(ch, "")


def keep_language(text: str) -> bool:
    core = strip_handles_and_links(text)
    letters = [c for c in core if c.isalpha()]
    if not letters:
        return True                      # emoji or punctuation only
    if sum(map(_is_latin, letters)) / len(letters) < 0.5:
        return False                     # mostly another script
    if len(letters) < 15:
        return True                      # too short to detect reliably
    lang, prob = LANG_ID.classify(core)
    return lang == "en" or prob < 0.8


def clean_and_split(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Steps 1-5 of the rules, in the notebook's order. Adds 'text' and 'split' columns."""
    df = df[~df["CommentID"].str.contains("_aug", regex=False)]
    report["rows_after_dropping_aug"] = len(df)

    df = df[df["Sentiment"].isin(LABEL2ID)].copy()
    df["text"] = df["CommentText"].map(preprocess)
    df = df[df["text"].map(lambda t: bool(strip_handles_and_links(t)))]
    report["rows_after_dropping_empty"] = len(df)

    df = df.sort_values("CommentID", kind="stable")
    df = df.loc[~df["text"].map(dedup_key).duplicated(keep="first")].copy()
    report["rows_after_dedup"] = len(df)

    df["split"] = df["VideoID"].map(split_of)
    report["rows_per_split_before_language_filter"] = df["split"].value_counts().to_dict()
    report["videos_per_split"] = df.groupby("split")["VideoID"].nunique().to_dict()
    return df


def sample_split(pool: pd.DataFrame, split: str) -> pd.DataFrame:
    """Sample one split from its language-filtered pool, exactly as the notebook does."""
    if split == "train":
        out = pd.concat([pool[pool["Sentiment"] == lab].sample(N_TRAIN_PER_CLASS, random_state=SEED)
                         for lab in LABEL2ID])
        return out.sample(frac=1, random_state=SEED).reset_index(drop=True)
    n = N_VAL if split == "val" else N_TEST
    return pool.sample(n, random_state=SEED).reset_index(drop=True)
