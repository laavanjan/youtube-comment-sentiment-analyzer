# The Flask API with the fine-tuned 8-bit ONNX model. No PyTorch.
#
#   docker build --build-arg HF_MODEL_REPO=owner/name --build-arg HF_MODEL_REVISION=<commit> -t yt-sentiment-api .
#   docker run --rm -p 5000:5000 yt-sentiment-api
#
# Without HF_MODEL_REPO the model isn't downloaded at build time; mount it instead:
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

COPY src/ src/
COPY flask_api/ flask_api/
COPY scripts/__init__.py scripts/download_model.py scripts/
COPY lgbm_model.pkl tfidf_vectorizer.pkl ./

ARG HF_MODEL_REPO=
ARG HF_MODEL_REVISION=main
RUN if [ -n "$HF_MODEL_REPO" ]; then \
        HF_MODEL_REPO="$HF_MODEL_REPO" HF_MODEL_REVISION="$HF_MODEL_REVISION" python -m scripts.download_model; \
    fi

RUN useradd --create-home --uid 1000 app
USER app

ENV SENTIMENT_BACKEND=onnx \
    ONNX_THREADS=0
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4)"

# One worker so the model is loaded once; ONNX Runtime uses every core for each request.
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "2", "--timeout", "120", "flask_api.main:app"]
