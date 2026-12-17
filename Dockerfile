# The Flask API with the fine-tuned 8-bit ONNX model. No PyTorch.
#
#   docker build -t yt-sentiment-api .
#   docker run --rm -p 5000:5000 yt-sentiment-api
#
# The model is downloaded from Hugging Face at build time and its SHA-256 checked. To skip the
# download (--build-arg DOWNLOAD_MODEL=0), mount the model instead:
#   docker run --rm -p 5000:5000 -v "$PWD/models/onnx:/app/models/onnx:ro" yt-sentiment-api
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NLTK_DATA=/usr/local/share/nltk_data \
    MPLCONFIGDIR=/tmp/matplotlib

# LightGBM needs the OpenMP runtime. tini runs as process 1, so gunicorn doesn't collect the
# health-check processes and log them as crashed workers.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt \
    && python -m nltk.downloader -d "$NLTK_DATA" stopwords wordnet

# The model comes before the app code, so a code change doesn't download (or push) it again.
COPY scripts/__init__.py scripts/download_model.py scripts/
ARG DOWNLOAD_MODEL=1
RUN if [ "$DOWNLOAD_MODEL" = "1" ]; then python -m scripts.download_model; fi

COPY lgbm_model.pkl tfidf_vectorizer.pkl ./
COPY src/ src/
COPY flask_api/ flask_api/

RUN useradd --create-home --uid 1000 app
USER app

# Batches of 32: 3.95 s for 500 comments on 2 vCPUs (results/onnx_benchmark.json).
# ONNX_BATCH_SIZE=1 gives every comment a fixed label but takes 5.4 s.
ENV SENTIMENT_BACKEND=onnx \
    ONNX_THREADS=0 \
    ONNX_BATCH_SIZE=32
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4)"

# One worker so the model is loaded once; ONNX Runtime uses every core for each request.
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "2", "--timeout", "120", "flask_api.main:app"]
