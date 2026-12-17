import pandas as pd
import flask
import pytest

from flask_api import main
from flask_api.main import MAX_COMMENTS, app, sentiment_model

PNG = b"\x89PNG\r\n\x1a\n"
LABELS = {-1, 0, 1}


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.get_json()
    assert body["status"] == "ok"
    assert body["model"]["source"] == "local"
    assert body["model"]["name"] and body["model"]["version"]


def test_model_uses_app_labels():
    assert set(int(c) for c in sentiment_model.model.classes_) == LABELS


def test_predict(client):
    comments = ["I love this video", "This is terrible", "Posted on Tuesday", "\U0001F602", ""]
    r = client.post("/predict", json={"comments": comments})
    assert r.status_code == 200
    body = r.get_json()
    assert [item["comment"] for item in body] == comments
    for item in body:
        assert isinstance(item["sentiment"], int) and item["sentiment"] in LABELS


def test_predict_with_timestamps(client):
    items = [{"text": "Great video", "timestamp": "2024-05-01T10:00:00Z"},
             {"text": "Awful", "timestamp": "2024-06-01T10:00:00Z"}]
    r = client.post("/predict_with_timestamps", json={"comments": items})
    assert r.status_code == 200
    body = r.get_json()
    assert [b["timestamp"] for b in body] == [i["timestamp"] for i in items]
    assert [b["comment"] for b in body] == [i["text"] for i in items]
    for item in body:
        assert isinstance(item["sentiment"], str) and int(item["sentiment"]) in LABELS


def test_accepts_the_maximum_number_of_comments(client):
    r = client.post("/predict", json={"comments": ["nice"] * MAX_COMMENTS})
    assert r.status_code == 200
    assert len(r.get_json()) == MAX_COMMENTS


@pytest.mark.parametrize("path, payload", [
    ("/predict", None),
    ("/predict", []),
    ("/predict", {}),
    ("/predict", {"comments": []}),
    ("/predict", {"comments": "just a string"}),
    ("/predict", {"comments": ["ok", 5]}),
    ("/predict", {"comments": ["x"] * (MAX_COMMENTS + 1)}),
    ("/predict_with_timestamps", {"comments": ["no timestamp"]}),
    ("/predict_with_timestamps", {"comments": [{"text": 1, "timestamp": "2024-01-01"}]}),
    ("/predict_with_timestamps", {"comments": [{"text": "hi"}]}),
    ("/generate_chart", {}),
    ("/generate_chart", {"sentiment_counts": {"1": 0, "0": 0, "-1": 0}}),
    ("/generate_chart", {"sentiment_counts": {"1": -3, "0": 5}}),
    ("/generate_chart", {"sentiment_counts": {"1": "lots"}}),
    ("/generate_chart", {"sentiment_counts": [1, 2, 3]}),
    ("/generate_wordcloud", {"comments": ["\U0001F602\U0001F602"]}),
    ("/generate_wordcloud", {"comments": [None]}),
    ("/generate_trend_graph", {}),
    ("/generate_trend_graph", {"sentiment_data": [{"timestamp": "2024-01-01", "sentiment": 5}]}),
    ("/generate_trend_graph", {"sentiment_data": [{"timestamp": "not a date", "sentiment": 1}]}),
    ("/generate_trend_graph", {"sentiment_data": [{"sentiment": 1}]}),
])
def test_bad_input_returns_400(client, path, payload):
    r = client.post(path, json=payload) if payload is not None else client.post(path, data="not json")
    assert r.status_code == 400
    assert r.get_json()["error"]


def test_generate_chart(client):
    r = client.post("/generate_chart", json={"sentiment_counts": {"1": 5, "0": 3, "-1": 2}})
    assert r.status_code == 200 and r.mimetype == "image/png"
    assert r.data.startswith(PNG)


def test_generate_wordcloud(client):
    r = client.post("/generate_wordcloud", json={"comments": ["great video", "really great editing"]})
    assert r.status_code == 200 and r.data.startswith(PNG)


def test_generate_trend_graph(client):
    data = [{"timestamp": "2024-01-15T10:00:00Z", "sentiment": 1},
            {"timestamp": "2024-01-20T10:00:00Z", "sentiment": -1},
            {"timestamp": "2024-04-02T10:00:00Z", "sentiment": "0"}]
    r = client.post("/generate_trend_graph", json={"sentiment_data": data})
    assert r.status_code == 200 and r.data.startswith(PNG)


def test_cors_allows_extensions_only(client):
    ext = client.post("/predict", json={"comments": ["hi"]},
                      headers={"Origin": "chrome-extension://abcdefghijklmnopabcdefghijklmnop"})
    assert ext.headers.get("Access-Control-Allow-Origin") == "chrome-extension://abcdefghijklmnopabcdefghijklmnop"
    site = client.post("/predict", json={"comments": ["hi"]}, headers={"Origin": "https://example.com"})
    assert "Access-Control-Allow-Origin" not in site.headers


@pytest.mark.parametrize("first, last, expected", [
    ("2026-12-17T08:00:00Z", "2026-12-17T11:36:00Z", "Hourly"),   # video from this morning
    ("2026-12-15T11:00:00Z", "2026-12-17T11:00:00Z", "Hourly"),   # exactly 2 days
    ("2026-11-01T00:00:00Z", "2026-12-17T00:00:00Z", "Daily"),
    ("2025-06-01T00:00:00Z", "2026-12-17T00:00:00Z", "Weekly"),
    ("2019-01-01T00:00:00Z", "2026-12-17T00:00:00Z", "Monthly"),
])
def test_trend_graph_time_step_follows_the_span(first, last, expected):
    timestamps = pd.to_datetime(pd.Series([first, last]), utc=True)
    assert main.trend_period(timestamps)[1] == expected


@pytest.mark.parametrize("timestamps", [
    ["2026-12-17T08:00:00Z"],                                          # one comment
    [f"2026-12-17T{h:02d}:15:00Z" for h in range(0, 12)],              # hourly
    [f"2026-{m:02d}-01T00:00:00Z" for m in range(1, 13)] * 3,          # weekly
])
def test_generate_trend_graph_for_each_time_step(client, timestamps):
    data = [{"timestamp": t, "sentiment": (i % 3) - 1} for i, t in enumerate(timestamps)]
    r = client.post("/generate_trend_graph", json={"sentiment_data": data})
    assert r.status_code == 200 and r.data.startswith(PNG)


@pytest.mark.parametrize("timestamps, span_days", [
    ([f"2026-12-17T10:{m:02d}:00Z" for m in range(55)], 2 / 24),       # all in one hour: 09:00 to 11:00
    ([f"2026-12-{d:02d}T10:00:00Z" for d in range(1, 11)], None),       # several days: left to matplotlib
])
def test_trend_graph_axis_for_a_single_period(client, monkeypatch, timestamps, span_days):
    figures = []
    monkeypatch.setattr(main, "_png", lambda fig: figures.append(fig) or flask.Response(b"", mimetype="image/png"))
    data = [{"timestamp": t, "sentiment": (i % 3) - 1} for i, t in enumerate(timestamps)]
    assert client.post("/generate_trend_graph", json={"sentiment_data": data}).status_code == 200
    left, right = figures[0].axes[0].get_xlim()
    if span_days is None:
        assert right - left < 30   # not stretched over years
    else:
        assert right - left == pytest.approx(span_days)


def test_home_is_the_dashboard_with_a_strict_policy(client):
    r = client.get("/")
    assert r.status_code == 200 and r.mimetype == "text/html"
    page = r.get_data(as_text=True)
    assert 'id="analyse-form"' in page and '<script src="/static/dashboard.js">' in page
    assert "YouTube comment sentiment API by laavanjan" in page
    csp = r.headers["Content-Security-Policy"]
    assert "script-src 'self'" in csp and "connect-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "<script>" not in page  # no inline scripts: the policy would block them


def test_dashboard_script_is_served(client):
    r = client.get("/static/dashboard.js")
    assert r.status_code == 200 and "javascript" in r.mimetype
    assert "/analyze_video" in r.get_data(as_text=True)
