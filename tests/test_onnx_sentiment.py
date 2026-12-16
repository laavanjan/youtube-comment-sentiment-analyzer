from pathlib import Path

import pandas as pd
import pytest

from src.onnx_sentiment import MAX_LENGTH, preprocess

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "onnx"
needs_model = pytest.mark.skipif(not (MODEL_DIR / "model_int8.onnx").exists(),
                                 reason="ONNX model not downloaded (python -m scripts.download_model)")
SAMPLES = ["@Some-One thanks!! https://youtu.be/x", "line one\n@bob two", "mail me@x.com", "  spaced  ", "",
           "\U0001F602\U0001F602", "http alone", "I don't like this"]


def test_preprocess_matches_training():
    youtube_data = pytest.importorskip("src.youtube_data")  # needs py3langid
    for s in SAMPLES:
        assert preprocess(s) == youtube_data.preprocess(s)


@pytest.fixture(scope="module")
def model():
    from src.onnx_sentiment import OnnxSentimentModel
    return OnnxSentimentModel(MODEL_DIR, threads=2)


@needs_model
def test_tokenizer_matches_transformers(model):
    transformers = pytest.importorskip("transformers")
    reference = transformers.AutoTokenizer.from_pretrained(str(MODEL_DIR))
    texts = [preprocess(s) for s in SAMPLES] + ["word " * 400]
    ours = model.tokenizer.encode_batch(texts)
    for text, enc in zip(texts, ours):
        ref = reference(text, truncation=True, max_length=MAX_LENGTH)["input_ids"]
        assert [i for i, m in zip(enc.ids, enc.attention_mask) if m] == ref


@needs_model
def test_labels_are_app_labels_in_original_order(model):
    comments = ["I love this so much!", "This is the worst video ever", "What camera is this?"] * 15
    labels = model.predict(comments)
    assert len(labels) == len(comments) and set(labels) <= {-1, 0, 1}
    assert labels[:3] == [1, -1, 0]
    assert model.predict(comments[::-1]) == labels[::-1]
    assert [model.predict([c])[0] for c in comments[:3]] == labels[:3]


@needs_model
def test_emoji_empty_and_very_long_comments(model):
    labels = model.predict(["\U0001F602\U0001F602\U0001F602", "", "great " * 5000, "@user http"])
    assert len(labels) == 4 and set(labels) <= {-1, 0, 1}


@needs_model
def test_close_to_the_phase_3_predictions(model):
    """Same 500 comments as results/comparison.json. Batches are now sorted by tokens, not
    characters, which regroups comments; the 8-bit model's per-batch scale then changes a few
    labels (see OnnxSentimentModel.predict), so require near-identical rather than identical."""
    test = pd.read_csv(ROOT / "data" / "human_test" / "human_test.csv", keep_default_na=False)
    expected = pd.read_csv(ROOT / "results" / "comparison_predictions.csv")["finetuned_int8_onnx"] - 1
    agreement = (pd.Series(model.predict(test["text"].tolist())) == expected).mean()
    assert agreement >= 0.95


@needs_model
def test_batch_size_one_labels_do_not_depend_on_other_comments():
    from src.onnx_sentiment import OnnxSentimentModel
    single = OnnxSentimentModel(MODEL_DIR, threads=2, batch_size=1)
    comments = ["not bad at all honestly", "meh", "this changed my life 😭🙏", "worst. video. ever.", "first"]
    alone = [single.predict([c])[0] for c in comments]
    assert single.predict(comments) == alone
    assert single.predict(comments[::-1] + ["filler comment"] * 7)[:5] == alone[::-1]


def test_batch_size_must_be_positive():
    from src.onnx_sentiment import OnnxSentimentModel
    with pytest.raises(ValueError):
        OnnxSentimentModel(MODEL_DIR, batch_size=0)


@needs_model
def test_api_contract_with_the_onnx_backend(model, monkeypatch):
    from flask_api import main
    monkeypatch.setattr(main, "sentiment_model", model)
    client = main.app.test_client()

    r = client.post("/predict", json={"comments": ["I love it", "awful"]})
    assert r.status_code == 200
    assert all(isinstance(i["sentiment"], int) and i["sentiment"] in (-1, 0, 1) for i in r.get_json())

    r = client.post("/predict_with_timestamps", json={"comments": [{"text": "I love it", "timestamp": "2024-01-01T00:00:00Z"}]})
    body = r.get_json()
    assert r.status_code == 200 and body[0]["sentiment"] in ("-1", "0", "1") and body[0]["timestamp"] == "2024-01-01T00:00:00Z"
