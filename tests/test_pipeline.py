"""The continuous training pipeline (src/pipeline), with fake S3, YouTube, Gemini and Lambda."""
import io
import json
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.pipeline import champion, collect, datacheck, evaluate, gemini, label, monitor, retrain
from src.pipeline.store import Store, sha256_file

NOW = datetime(2026, 12, 17, 3, 15, tzinfo=timezone.utc)


class FakeS3:
    class exceptions:
        class NoSuchKey(Exception):
            pass

    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body, ContentType=None):
        self.objects[Key] = Body if isinstance(Body, bytes) else Body.encode()

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise self.exceptions.NoSuchKey(Key)
        return {"Body": io.BytesIO(self.objects[Key])}

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        return {"Contents": [{"Key": k} for k in self.objects if k.startswith(Prefix)], "IsTruncated": False}

    def upload_file(self, path, bucket, key):
        self.objects[key] = Path(path).read_bytes()

    def download_file(self, bucket, key, path):
        Path(path).write_bytes(self.objects[key])


class FakeLambda:
    def __init__(self):
        self.calls = []

    def update_function_configuration(self, **kwargs):
        self.calls.append(kwargs)


@pytest.fixture
def store():
    return Store(client=FakeS3(), bucket="test-bucket")


# --- collect ----------------------------------------------------------------------------

def youtube_opener(videos, comments_per_video=3, disabled=()):
    def opener(url, timeout):
        if "/videos?" in url:
            return io.BytesIO(json.dumps({"items": [{"id": v} for v in videos]}).encode())
        vid = url.split("videoId=")[1].split("&")[0]
        if vid in disabled:
            body = json.dumps({"error": {"message": "off", "errors": [{"reason": "commentsDisabled"}]}}).encode()
            raise urllib.error.HTTPError(url, 403, "off", {}, io.BytesIO(body))
        items = [{"snippet": {"topLevelComment": {"snippet": {
            "textOriginal": f"{vid} comment {i}", "publishedAt": "2026-12-16T10:00:00Z",
            "authorChannelId": {"value": "UCsecretchannel"}}}}} for i in range(comments_per_video)]
        return io.BytesIO(json.dumps({"items": items}).encode())
    return opener


def test_collect_keeps_text_and_dates_but_no_usernames(store):
    key, report = collect.collect(store, "KEY", n_videos=3, opener=youtube_opener(["aaa", "bbb", "ccc"], disabled={"bbb"}),
                                  now=NOW)
    assert key == "comments/2026-12-17/031500.jsonl"
    assert report == {"videos": 3, "videos_skipped": 1, "comments": 6}
    rows = store.get_jsonl(key)
    assert set(rows[0]) == {"video_id", "text", "published_at", "fetched_at"}
    assert "UCsecretchannel" not in store.get_bytes(key).decode()


def test_collect_with_nothing_saves_nothing(store):
    key, report = collect.collect(store, "KEY", opener=youtube_opener([]), now=NOW)
    assert key is None and store.list_keys("comments/") == []


# --- data check ---------------------------------------------------------------------------

def test_data_check_drops_empty_non_english_and_duplicates():
    rows = [{"text": "I love this song so much"}, {"text": "i LOVE this   song so much"},
            {"text": "@someone https://x.y"}, {"text": "Это лучшая песня которую я слышал в этом году"},
            {"text": "Great video @bob, see http://example.com"}, {"text": "already seen comment here"}]
    kept, report = datacheck.check(rows, seen={"already seen comment here"})
    assert [r["text"] for r in kept] == ["I love this song so much", "Great video @user see http"]  # @\S+ takes the comma too, as in the dataset
    assert report == {"in": 6, "empty": 1, "not_english": 1, "duplicate": 2, "kept": 2}


# --- Gemini -------------------------------------------------------------------------------

def gemini_opener(answers, fail_first=0):
    state = {"calls": 0, "requests": []}

    def opener(request, timeout):
        state["calls"] += 1
        state["requests"].append(request)
        if state["calls"] <= fail_first:
            raise urllib.error.HTTPError(request.full_url, 429, "slow down", {}, io.BytesIO(b"{}"))
        body = {"candidates": [{"content": {"parts": [{"text": json.dumps(answers)}]}}]}
        return io.BytesIO(json.dumps(body).encode())
    opener.state = state
    return opener


def test_gemini_keeps_only_valid_answers_and_keeps_the_key_out_of_the_url():
    answers = [{"id": 0, "label": "positive", "confidence": "high"}, {"id": 1, "label": "angry", "confidence": "high"},
               {"id": 7, "label": "neutral", "confidence": "low"}, {"id": 2, "label": "negative", "confidence": "low"}]
    opener = gemini_opener(answers, fail_first=2)
    out = gemini.label_batch([{"id": i, "text": f"c{i}"} for i in range(3)], "SECRET", opener=opener, sleep=lambda s: None)
    assert out == {0: ("positive", "high"), 2: ("negative", "low")}
    request = opener.state["requests"][-1]
    assert opener.state["calls"] == 3 and "SECRET" not in request.full_url
    assert request.get_header("X-goog-api-key") == "SECRET"


def test_gemini_errors_dont_show_the_key():
    def opener(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 400, "bad", {}, io.BytesIO(b"{}"))
    with pytest.raises(gemini.GeminiError) as e:
        gemini.label_batch([{"id": 0, "text": "x"}], "SECRET", opener=opener)
    assert "SECRET" not in str(e.value)


# --- labelling ----------------------------------------------------------------------------

class FakeModel:
    """Positive and sure for 'love', unsure for everything else."""

    def predict_proba(self, texts):
        return np.array([[0.05, 0.05, 0.9] if "love" in t else [0.3, 0.4, 0.3] for t in texts])

    def predict(self, texts):
        return [int(p.argmax()) - 1 for p in self.predict_proba(texts)]


def test_least_certain_picks_the_lowest_top_probability():
    rows = [{"text": "I love it"}, {"text": "what is this"}, {"text": "love love"}]
    chosen = label.least_certain(FakeModel(), rows, 1)
    assert chosen == [{"text": "what is this", "model_label": "neutral", "model_prob": 0.4}]


def test_label_file_sends_uncertain_comments_and_drops_low_confidence(store, monkeypatch):
    monkeypatch.setattr(label, "_last_request", [None])
    store.put_jsonl("comments/2026-12-17/031500.jsonl", [
        {"video_id": "v", "text": t} for t in ("I love this video", "this is the worst", "what camera is it", "meh ok then")])
    sent = []

    def labeller(items, api_key, model):
        sent.extend(i["text"] for i in items)
        return {i["id"]: ("negative" if "worst" in i["text"] else "neutral", "low" if "meh" in i["text"] else "high")
                for i in items}

    assert label.unlabelled_comment_keys(store) == ["comments/2026-12-17/031500.jsonl"]
    waits = []
    report = label.label_file(store, "comments/2026-12-17/031500.jsonl", FakeModel(), "KEY", n=3, batch=2,
                              labeller=labeller, clock=lambda: 100.0, sleep=waits.append)
    assert waits == [5.0]  # two requests, 5 s apart (the free tier allows 15 a minute)
    assert "I love this video" not in sent and len(sent) == 3
    rows = store.get_jsonl("labels/2026-12-17/031500.jsonl")
    assert sorted(r["text"] for r in rows) == ["this is the worst", "what camera is it"]
    assert report["labels_kept"] == 2 and report["sent_to_agent"] == 3
    assert label.unlabelled_comment_keys(store) == []


# --- champion -----------------------------------------------------------------------------

def make_version(tmp_path, name):
    d = tmp_path / name
    (d / "pytorch").mkdir(parents=True)
    (d / "model_int8.onnx").write_bytes(f"onnx {name}".encode())
    (d / "tokenizer.json").write_text("{}")
    (d / "pytorch" / "model.safetensors").write_bytes(f"weights {name}".encode())
    return d


def test_versions_upload_download_and_check_hashes(store, tmp_path):
    src = make_version(tmp_path, "v1")
    info = champion.upload_version(store, "v1", src, src / "pytorch", parent=None)
    assert info["files"]["model_int8.onnx"] == sha256_file(src / "model_int8.onnx")
    got = champion.download_version(store, "v1", tmp_path / "dl")
    assert (got / "model_int8.onnx").read_bytes() == b"onnx v1" and not (got / "pytorch").exists()
    champion.download_version(store, "v1", tmp_path / "dl2", pytorch=True)
    assert (tmp_path / "dl2" / "pytorch" / "model.safetensors").exists()
    store.client.objects["models/v1/model_int8.onnx"] = b"tampered"
    with pytest.raises(champion.ChecksumMismatch):
        champion.download_version(store, "v1", tmp_path / "dl3")
    assert not (tmp_path / "dl3" / "model_int8.onnx").exists()


def test_promote_keeps_history_and_rollback_goes_back(store, tmp_path):
    lam = FakeLambda()
    for v in ("v1", "v2"):
        d = make_version(tmp_path, v)
        champion.upload_version(store, v, d, d / "pytorch", parent=None)
    champion.set_champion(store, "v1", "first", lam)
    pointer = champion.set_champion(store, "v2", "better", lam)
    assert pointer["version"] == "v2" and pointer["history"][0]["version"] == "v1"
    assert champion.rollback(store, "bad labels", lam) == "v1"
    assert champion.read_pointer(store)["version"] == "v1"
    assert [c["Description"] for c in lam.calls] == ["champion v1", "champion v2", "champion v1"]
    with pytest.raises(FileNotFoundError):
        champion.set_champion(store, "v9", "missing", lam)


# --- evaluation and promotion rules --------------------------------------------------------

LIVE = {"macro_f1": 0.770, "recall_negative": 0.82, "seconds_500": 10.0, "api_ok": True}


@pytest.mark.parametrize("change, promote, failed", [
    ({"macro_f1": 0.781}, True, []),
    ({"macro_f1": 0.779}, False, ["macro F1"]),
    ({"macro_f1": 0.79, "recall_negative": 0.81}, False, ["negative recall"]),
    ({"macro_f1": 0.79, "seconds_500": 11.5}, False, ["slower"]),
    ({"macro_f1": 0.79, "api_ok": False}, False, ["API"]),
])
def test_promotion_rules(change, promote, failed):
    ok, checks = evaluate.decide({**LIVE, **change}, LIVE)
    assert ok is promote
    assert [c["rule"] for c in checks if not c["passed"]] == [c["rule"] for c in checks
                                                             if any(f in c["rule"] for f in failed)]


def test_scores_convert_app_labels():
    s = evaluate.scores(FakeModel(), ["love it", "hmm", "love"], [2, 1, 0])
    assert s["accuracy"] == pytest.approx(2 / 3, abs=1e-4) and s["n"] == 3


# --- retraining ---------------------------------------------------------------------------

@pytest.mark.parametrize("n, days, force, go", [
    (1000, 1, False, True), (999, 1, False, False), (200, 28, False, True), (200, 27, False, False),
    (199, 40, False, False), (300, None, False, True), (20, 1, True, True), (19, 1, True, False)])
def test_when_to_train(n, days, force, go):
    last = None if days is None else NOW - timedelta(days=days)
    assert retrain.should_train(n, last, NOW, force)[0] is go


def test_training_mix_adds_three_times_as_many_balanced_old_comments():
    new = pd.DataFrame({"text": [f"new {i}" for i in range(30)], "label": [0] * 30})
    train = pd.DataFrame({"text": [f"old {i}" for i in range(300)], "label": [i % 3 for i in range(300)]})
    mix, n_replay = retrain.training_mix(new, train, seed=1)
    assert n_replay == 90 and len(mix) == 120
    assert mix[mix["text"].str.startswith("old")]["label"].value_counts().to_dict() == {0: 30, 1: 30, 2: 30}


def test_gather_labels_skips_duplicates_and_test_comments(store):
    store.put_jsonl("labels/2026-12-10/a.jsonl", [{"text": "Great video", "label": "positive"},
                                                  {"text": "in the test set", "label": "neutral"}])
    store.put_jsonl("labels/2026-12-17/b.jsonl", [{"text": "great   VIDEO", "label": "positive"},
                                                  {"text": "awful", "label": "negative"}])
    df, files = retrain.gather_labels(store, exclude_keys={"in the test set"})
    assert df.to_dict("records") == [{"text": "Great video", "label": 2}, {"text": "awful", "label": 0}]
    assert [f["rows"] for f in files] == [2, 2]


@pytest.fixture
def retrain_setup(store, tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({"text": [f"test {i}" for i in range(6)], "label": [0, 1, 2] * 2}).to_csv(data / "test.csv", index=False)
    pd.DataFrame({"text": [f"old {i}" for i in range(600)], "label": [i % 3 for i in range(600)]}).to_csv(
        data / "train.csv", index=False)
    monkeypatch.setattr(retrain, "DATA_DIR", data)
    monkeypatch.setattr(retrain, "utc_now", lambda: NOW)
    v1 = make_version(tmp_path, "v1")
    champion.upload_version(store, "v1", v1, v1 / "pytorch", parent=None)
    champion.set_champion(store, "v1", "first", False)
    store.put_jsonl("labels/2026-12-17/a.jsonl", [{"text": f"new comment {i}", "label": "negative"} for i in range(30)])

    def fake_train(start, mix, out):
        Path(out).mkdir(parents=True)
        (Path(out) / "model.safetensors").write_bytes(b"new weights")
        return {"steps": 1, "rows": len(mix)}

    def fake_export(pytorch_dir, out_dir, tokenizer_json):
        (Path(out_dir) / "model_int8.onnx").write_bytes(b"new onnx")
        (Path(out_dir) / "tokenizer.json").write_text("{}")

    return {"train": fake_train, "export": fake_export, "work": tmp_path / "work"}


def results(candidate_f1):
    return {"live": {**LIVE}, "candidate": {**LIVE, "macro_f1": candidate_f1}}


def test_retrain_promotes_a_better_model(store, retrain_setup, monkeypatch):
    monkeypatch.setattr(retrain, "compare", lambda live, cand, test: results(0.80))
    lam = FakeLambda()
    report = retrain.run(store, force=True, lambda_client=lam, **retrain_setup)
    assert report["decision"] == "promoted 20261217-0315 (was v1)"
    assert report["training"]["rows"] == 120  # 30 new + 90 old
    assert champion.read_pointer(store)["version"] == "20261217-0315"
    assert champion.manifest(store, "20261217-0315")["training_data"]["new_labels"] == 30
    assert lam.calls == [{"FunctionName": "yt-sentiment-api", "Description": "champion 20261217-0315"}]


def test_retrain_keeps_the_live_model_when_the_new_one_isnt_better(store, retrain_setup, monkeypatch):
    monkeypatch.setattr(retrain, "compare", lambda live, cand, test: results(0.775))
    report = retrain.run(store, force=True, lambda_client=FakeLambda(), **retrain_setup)
    assert report["decision"].startswith("kept the live model: macro F1")
    assert champion.read_pointer(store)["version"] == "v1"
    assert store.get_json("models/runs/20261217-0315.json")["new_labels"] == 30
    assert champion.manifest(store, "20261217-0315") is None


def test_retrain_waits_for_enough_labels(store, retrain_setup):
    report = retrain.run(store, **retrain_setup)
    assert report["decision"].startswith("not trained: too few new labels: 30")


# --- monitoring ---------------------------------------------------------------------------

def test_monitor_alerts():
    calm = {"invocations": 1000, "errors": 10, "p90_ms": 15_000}
    mix = {"neg": 300, "neu": 400, "pos": 300}
    assert monitor.alerts(calm, mix, mix) == []
    assert "error rate" in monitor.alerts({**calm, "errors": 80}, mix, mix)[0]
    assert "90% of requests" in monitor.alerts({**calm, "p90_ms": 45_000}, mix, mix)[0]
    shifted = {"neg": 600, "neu": 200, "pos": 200}
    assert [a.split()[0] for a in monitor.alerts(calm, shifted, mix)] == ["negative", "neutral"]
    assert monitor.alerts(calm, {"neg": 90, "neu": 5, "pos": 5}, mix) == []  # too few labels to judge


# --- the API ------------------------------------------------------------------------------

def test_api_logs_the_label_mix(capsys):
    from flask_api import main

    main.app.test_client().post("/predict", json={"comments": ["I love it", "terrible", "ok"]})
    line = [json.loads(l) for l in capsys.readouterr().out.splitlines() if '"event": "labels"' in l][-1]
    assert line["endpoint"] == "/predict" and line["n"] == 3 and line["neg"] + line["neu"] + line["pos"] == 3
