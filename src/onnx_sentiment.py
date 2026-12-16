"""The fine-tuned RoBERTa model in 8-bit ONNX, for the API. Needs no PyTorch.

Returns the app's labels: -1 negative, 0 neutral, 1 positive.
"""
import hashlib
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_FILE = "model_int8.onnx"
TOKENIZER_FILE = "tokenizer.json"
BATCH_SIZE = 32
MAX_LENGTH = 128

# Same rules as preprocess() in src/youtube_data.py, which the model was trained with
# (tests/test_onnx_sentiment.py checks they match). Kept here so the API doesn't need py3langid.
HANDLE_RE = re.compile(r"(?<!\S)@\S+")
URL_RE = re.compile(r"(?<!\S)http\S*")


def preprocess(text: str) -> str:
    """Usernames become @user and links become http. No other cleaning."""
    return URL_RE.sub("http", HANDLE_RE.sub("@user", text)).strip()


class OnnxSentimentModel:
    def __init__(self, model_dir: Path, threads: int = 0):
        model_path = Path(model_dir) / MODEL_FILE
        tokenizer_path = Path(model_dir) / TOKENIZER_FILE
        for path in (model_path, tokenizer_path):
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing. Download the model with: python -m scripts.download_model")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads  # 0 = one per CPU core
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(MAX_LENGTH)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")

        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        self.info = {"name": "roberta-finetuned-int8-onnx", "version": digest[:12], "source": "onnx"}

    def predict(self, comments):
        """App labels for the comments, in the same order. Runs batches of 32 shortest-first,
        so each batch has little padding."""
        texts = [preprocess(c) for c in comments]
        order = np.argsort([len(t) for t in texts], kind="stable")
        labels = np.empty(len(texts), dtype=np.int64)
        for start in range(0, len(texts), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            encodings = self.tokenizer.encode_batch([texts[i] for i in idx])
            inputs = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            }
            logits = self.session.run(["logits"], inputs)[0]
            labels[idx] = logits.argmax(axis=-1) - 1  # model 0/1/2 -> app -1/0/1
        return labels.tolist()
