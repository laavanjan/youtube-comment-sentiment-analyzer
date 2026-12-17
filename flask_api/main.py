"""Flask API for the YouTube comment sentiment extension and the dashboard at "/".

Labels: -1 negative, 0 neutral, 1 positive.

Run for development (from the repo root):   python -m flask_api.main
Run with Gunicorn (Linux or macOS):         gunicorn -w 2 -b 127.0.0.1:5000 flask_api.main:app

Settings come from environment variables or a .env file; see .env.example.
SENTIMENT_BACKEND picks the model: "lightgbm" (default, files in the repo) or "onnx"
(the fine-tuned RoBERTa model; download it first with python -m scripts.download_model).
"""
try:  # On Windows, onnxruntime must load before pandas/pyarrow (they ship an older msvcp140.dll).
    import onnxruntime  # noqa: F401
except ImportError:
    pass

import hashlib
import io
import json
import logging
import os
import pickle
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_file, send_from_directory
from flask_cors import CORS
from matplotlib.figure import Figure
from wordcloud import WordCloud

from flask_api.youtube import VIDEO_ID_RE, DailyQuota, RateLimiter, TtlCache, YouTubeError, fetch_comments
from src.text_cleaning import clean_comment, english_stopwords, ensure_nltk_data

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "5000"))
DEBUG = os.environ.get("FLASK_DEBUG", "0").lower() in ("1", "true", "yes")
MAX_COMMENTS = int(os.environ.get("MAX_COMMENTS", "500"))
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
MODEL_PATH = ROOT / os.environ.get("MODEL_PATH", "lgbm_model.pkl")
VECTORIZER_PATH = ROOT / os.environ.get("VECTORIZER_PATH", "tfidf_vectorizer.pkl")
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI") or None
MLFLOW_MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "yt_chrome_plugin_model")
MLFLOW_MODEL_VERSION = os.environ.get("MLFLOW_MODEL_VERSION", "1")
SENTIMENT_BACKEND = os.environ.get("SENTIMENT_BACKEND", "lightgbm").strip().lower()
ONNX_MODEL_DIR = ROOT / os.environ.get("ONNX_MODEL_DIR", "models/onnx")
ONNX_THREADS = int(os.environ.get("ONNX_THREADS", "0"))
ONNX_BATCH_SIZE = int(os.environ.get("ONNX_BATCH_SIZE", "32"))
# s3://<bucket>/models/champion.json: load the pipeline's live model from S3 instead of ONNX_MODEL_DIR
CHAMPION_URI = os.environ.get("CHAMPION_URI", "").strip()
# Server-side YouTube key for POST /analyze_video (optional; users can bring their own key instead)
YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY", "").strip()
ANALYSES_PER_HOUR = int(os.environ.get("ANALYSES_PER_HOUR", "20"))
CACHE_MINUTES = int(os.environ.get("CACHE_MINUTES", "60"))
YOUTUBE_DAILY_UNITS = int(os.environ.get("YOUTUBE_DAILY_UNITS", "9000"))
# Where the client's address comes from, for the per-address limit: "0" the connection itself,
# "1" X-Forwarded-For set by a reverse proxy such as Caddy, "lambda" the request details that the
# AWS Lambda Web Adapter passes on (clients can't fake these; X-Forwarded-For they can)
TRUST_PROXY = os.environ.get("TRUST_PROXY", "0").strip().lower()
if TRUST_PROXY in ("true", "yes"):
    TRUST_PROXY = "1"

logger = logging.getLogger("flask_api")


class LightGbmSentimentModel:
    """LightGBM + TF-IDF, loaded from the local .pkl files or from MLflow."""

    def __init__(self):
        with open(VECTORIZER_PATH, "rb") as f:
            self.vectorizer = pickle.load(f)
        if MLFLOW_TRACKING_URI:
            import mlflow  # only needed in this mode; install requirements-train.txt

            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            self.model = mlflow.pyfunc.load_model(f"models:/{MLFLOW_MODEL_NAME}/{MLFLOW_MODEL_VERSION}")
            self.info = {"name": MLFLOW_MODEL_NAME, "version": MLFLOW_MODEL_VERSION, "source": "mlflow",
                         "backend": "lightgbm"}
        else:
            data = MODEL_PATH.read_bytes()
            self.model = pickle.loads(data)
            self.info = {"name": "lightgbm-tfidf", "version": hashlib.sha256(data).hexdigest()[:12],
                         "source": "local", "backend": "lightgbm"}

    def predict(self, comments):
        features = self.vectorizer.transform([clean_comment(c) for c in comments])
        if self.info["source"] == "mlflow":
            # The MLflow model was logged with named, dense columns.
            features = pd.DataFrame(features.toarray(), columns=self.vectorizer.get_feature_names_out())
        return [int(p) for p in self.model.predict(features)]


def load_sentiment_model():
    if SENTIMENT_BACKEND == "lightgbm":
        return LightGbmSentimentModel()
    if SENTIMENT_BACKEND == "onnx":
        from src.onnx_sentiment import OnnxSentimentModel

        model_dir, champion = ONNX_MODEL_DIR, None
        if CHAMPION_URI:
            from src.pipeline.champion import load_champion

            model_dir, champion = load_champion(CHAMPION_URI)
        model = OnnxSentimentModel(model_dir, threads=ONNX_THREADS, batch_size=ONNX_BATCH_SIZE)
        model.info["backend"] = "onnx"
        if champion:
            model.info["champion"] = champion
        return model
    raise ValueError(f"SENTIMENT_BACKEND must be 'lightgbm' or 'onnx', not '{SENTIMENT_BACKEND}'.")


class InvalidInput(ValueError):
    """Bad request data. The message is sent back to the caller."""


def log_label_mix(endpoint, labels):
    """One JSON line per answer, for monitoring (src/pipeline/monitor.py reads them from CloudWatch)."""
    counts = {-1: 0, 0: 0, 1: 0}
    for label in labels:
        counts[int(label)] += 1
    print(json.dumps({"event": "labels", "endpoint": endpoint, "n": len(labels), "neg": counts[-1],
                      "neu": counts[0], "pos": counts[1],
                      "model": sentiment_model.info.get("champion") or sentiment_model.info.get("version")}), flush=True)


def _json_object():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise InvalidInput("Send a JSON object in the request body.")
    return data


def _items(data, key, missing_message):
    items = data.get(key)
    if items is None or items == [] or items == {}:
        raise InvalidInput(missing_message)
    if not isinstance(items, list):
        raise InvalidInput(f"'{key}' must be a list.")
    if len(items) > MAX_COMMENTS:
        raise InvalidInput(f"'{key}' can have at most {MAX_COMMENTS} items.")
    return items


def _comment_texts(data):
    comments = _items(data, "comments", "No comments provided")
    if not all(isinstance(c, str) for c in comments):
        raise InvalidInput("Every comment must be a string.")
    return comments


def _png(fig_or_image, **savefig_kwargs):
    buf = io.BytesIO()
    if isinstance(fig_or_image, Figure):
        fig_or_image.savefig(buf, format="png", **savefig_kwargs)
    else:
        fig_or_image.save(buf, format="PNG")
    buf.seek(0)
    return send_file(buf, mimetype="image/png")


ensure_nltk_data()  # fail at start-up, with a clear message, if the NLTK data is missing
sentiment_model = load_sentiment_model()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
CORS(app, origins=ALLOWED_ORIGINS or [re.compile(r"^chrome-extension://[a-z]+$")])
if TRUST_PROXY == "1":  # behind a reverse proxy such as Caddy: take the client address from X-Forwarded-For
    from werkzeug.middleware.proxy_fix import ProxyFix

    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1)

video_cache = TtlCache(max_items=500, ttl_seconds=CACHE_MINUTES * 60)
rate_limiter = RateLimiter(limit=ANALYSES_PER_HOUR)
youtube_quota = DailyQuota(limit=YOUTUBE_DAILY_UNITS)


@app.errorhandler(InvalidInput)
def handle_invalid_input(exc):
    return jsonify({"error": str(exc)}), 400


@app.errorhandler(413)
def handle_too_large(_exc):
    return jsonify({"error": "Request body is too large."}), 413


# The dashboard may load only its own script and styles, call only this API, and show YouTube thumbnails.
DASHBOARD_CSP = ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; "
                 "img-src 'self' blob: https://i.ytimg.com; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


@app.route("/")
def home():
    """The dashboard: paste a YouTube link, see the analysis (flask_api/static/dashboard.html)."""
    response = send_from_directory(app.static_folder, "dashboard.html")
    response.headers["Content-Security-Policy"] = DASHBOARD_CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-cache"
    return response


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": sentiment_model.info, "youtube_key": bool(YOUTUBE_API_KEY)})


@app.route("/predict", methods=["POST"])
def predict():
    comments = _comment_texts(_json_object())
    try:
        predictions = sentiment_model.predict(comments)
    except Exception:
        logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed"}), 500
    log_label_mix(request.path, predictions)
    return jsonify([{"comment": c, "sentiment": s} for c, s in zip(comments, predictions)])


@app.route("/predict_with_timestamps", methods=["POST"])
def predict_with_timestamps():
    items = _items(_json_object(), "comments", "No comments provided")
    if not all(isinstance(i, dict) and isinstance(i.get("text"), str) and "timestamp" in i for i in items):
        raise InvalidInput("Every comment must be an object with 'text' (a string) and 'timestamp'.")
    comments = [i["text"] for i in items]
    timestamps = [i["timestamp"] for i in items]
    try:
        predictions = sentiment_model.predict(comments)
    except Exception:
        logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed"}), 500
    log_label_mix(request.path, predictions)
    return jsonify([{"comment": c, "sentiment": str(s), "timestamp": t}
                    for c, s, t in zip(comments, predictions, timestamps)])


def client_address():
    if TRUST_PROXY == "lambda":
        try:
            return json.loads(request.headers["x-amzn-request-context"])["http"]["sourceIp"]
        except (KeyError, TypeError, ValueError):
            return "unknown"
    return request.remote_addr or "unknown"


@app.route("/analyze_video", methods=["POST"])
def analyze_video():
    """Fetch a video's latest comments with the server's YouTube key and label them.

    Request: {"video_id": "<11 characters>"}. Response: {"video_id", "comments": [{text,
    timestamp, authorId}], "predictions": [same items as /predict_with_timestamps], "note",
    "cached"}. Cached results don't count towards the hourly limit.
    """
    if not YOUTUBE_API_KEY:
        return jsonify({"error": "This server has no YouTube API key. Add your own key in the extension options."}), 503
    video_id = _json_object().get("video_id")
    if not isinstance(video_id, str) or not VIDEO_ID_RE.match(video_id):
        raise InvalidInput("'video_id' must be an 11-character YouTube video ID.")

    cached = video_cache.get(video_id)
    if cached is not None:
        return jsonify({**cached, "cached": True})

    wait = rate_limiter.hit(client_address())
    if wait:
        minutes = max(1, round(wait / 60))
        response = jsonify({"error": f"Too many new videos from your address. Try again in about {minutes} "
                                     f"minute{'s' if minutes != 1 else ''}, or add your own YouTube key in the browser extension's options."})
        response.headers["Retry-After"] = str(wait)
        return response, 429

    try:
        comments, note = fetch_comments(video_id, YOUTUBE_API_KEY, MAX_COMMENTS, youtube_quota)
    except YouTubeError as e:
        return jsonify({"error": e.message}), e.status
    try:
        labels = sentiment_model.predict([c["text"] for c in comments]) if comments else []
    except Exception:
        logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed"}), 500
    log_label_mix(request.path, labels)

    result = {
        "video_id": video_id,
        "comments": comments,
        "predictions": [{"comment": c["text"], "sentiment": str(s), "timestamp": c["timestamp"]}
                        for c, s in zip(comments, labels)],
        "note": note,
    }
    if note is None:  # don't keep a partial result for the whole cache period
        video_cache.put(video_id, result)
    return jsonify({**result, "cached": False})


@app.route("/generate_chart", methods=["POST"])
def generate_chart():
    counts = _json_object().get("sentiment_counts")
    if not counts:
        raise InvalidInput("No sentiment counts provided")
    if not isinstance(counts, dict):
        raise InvalidInput("'sentiment_counts' must be an object.")
    try:
        sizes = [int(counts.get(key, 0)) for key in ("1", "0", "-1")]
    except (TypeError, ValueError):
        raise InvalidInput("Sentiment counts must be whole numbers.") from None
    if any(s < 0 for s in sizes) or sum(sizes) == 0:
        raise InvalidInput("Sentiment counts must be zero or more, and not all zero.")

    fig = Figure(figsize=(6, 6))
    ax = fig.subplots()
    ax.pie(sizes, labels=["Positive", "Neutral", "Negative"], colors=["#36A2EB", "#C9CBCF", "#FF6384"],
           autopct="%1.1f%%", startangle=140, textprops={"color": "#212529"})
    ax.axis("equal")
    return _png(fig, transparent=True)


@app.route("/generate_wordcloud", methods=["POST"])
def generate_wordcloud():
    text = " ".join(clean_comment(c) for c in _comment_texts(_json_object()))
    if not text.strip():
        raise InvalidInput("No words left to draw after cleaning the comments.")
    cloud = WordCloud(width=800, height=400, background_color="black", colormap="Blues",
                      stopwords=set(english_stopwords()), collocations=False).generate(text)
    return _png(cloud.to_image())


# (longest span of comments, pandas resample rule, label, x-axis date format)
TREND_PERIODS = (
    (pd.Timedelta(days=2), "h", "Hourly", "%d %b %H:00"),
    (pd.Timedelta(days=90), "D", "Daily", "%d %b"),
    (pd.Timedelta(days=730), "W", "Weekly", "%d %b %Y"),
)


def trend_period(timestamps):
    """Pick the time step from how far apart the comments are, so a video posted yesterday
    gets hourly points instead of one monthly dot."""
    span = timestamps.max() - timestamps.min()
    for longest, rule, label, date_format in TREND_PERIODS:
        if span <= longest:
            return rule, label, date_format
    return "ME", "Monthly", "%Y-%m"


@app.route("/generate_trend_graph", methods=["POST"])
def generate_trend_graph():
    data = _items(_json_object(), "sentiment_data", "No sentiment data provided")
    try:
        df = pd.DataFrame(data)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df["sentiment"] = df["sentiment"].astype(int)
    except (KeyError, TypeError, ValueError):
        raise InvalidInput("Each item needs a valid 'timestamp' and a 'sentiment' of -1, 0 or 1.") from None
    if not df["sentiment"].isin([-1, 0, 1]).all():
        raise InvalidInput("Each item needs a valid 'timestamp' and a 'sentiment' of -1, 0 or 1.")

    rule, period, date_format = trend_period(df["timestamp"])
    counts = df.set_index("timestamp").resample(rule)["sentiment"].value_counts().unstack(fill_value=0)
    counts = counts.reindex(columns=[-1, 0, 1], fill_value=0)
    percentages = counts.div(counts.sum(axis=1), axis=0) * 100  # periods with no comments stay empty

    fig = Figure(figsize=(12, 6))
    ax = fig.subplots()
    for value, label, color in ((-1, "Negative", "red"), (0, "Neutral", "gray"), (1, "Positive", "green")):
        ax.plot(percentages.index, percentages[value], marker="o", linestyle="-", label=label, color=color)
    ax.set_title(f"{period} Sentiment Percentage Over Time ({len(df)} comments)")
    ax.set_xlabel({"Hourly": "Hour (UTC)", "Daily": "Day", "Weekly": "Week", "Monthly": "Month"}[period])
    ax.set_ylabel("Percentage of Comments (%)")
    ax.grid(True)
    ax.xaxis.set_major_formatter(mdates.DateFormatter(date_format))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=12))
    if len(percentages) == 1:
        # One period only (say, all comments within the same hour): matplotlib would otherwise
        # stretch the axis over years. Show that period with one step either side.
        when, step = percentages.index[0], pd.tseries.frequencies.to_offset(rule)
        ax.set_xlim(when - step, when + step)
        ax.set_xticks([when - step, when, when + step])
    ax.tick_params(axis="x", labelrotation=45)
    ax.legend()
    fig.tight_layout()
    return _png(fig)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(host=HOST, port=PORT, debug=DEBUG)
