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
BATCH_SIZE = 32  # default; 1 scores each comment alone (see predict)
MAX_LENGTH = 128

# Same rules as preprocess() in src/youtube_data.py, which the model was trained with
# (tests/test_onnx_sentiment.py checks they match). Kept here so the API doesn't need py3langid.
HANDLE_RE = re.compile(r"(?<!\S)@\S+")
URL_RE = re.compile(r"(?<!\S)http\S*")


def preprocess(text: str) -> str:
    """Usernames become @user and links become http. No other cleaning."""
    return URL_RE.sub("http", HANDLE_RE.sub("@user", text)).strip()


class OnnxSentimentModel:
    def __init__(self, model_dir: Path, threads: int = 0, batch_size: int = BATCH_SIZE):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.batch_size = batch_size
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
        self.tokenizer.no_padding()  # tokenizer.json pads to 128; predict() pads each batch itself
        self.pad_id = self.tokenizer.token_to_id("<pad>")

        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        self.info = {"name": "roberta-finetuned-int8-onnx", "version": digest[:12], "source": "onnx"}

    def predict(self, comments):
        """App labels for the comments, in the same order.

        All comments are tokenised first and sorted by their number of tokens, then run in
        batches (32 by default). Each batch is padded only to its own longest comment, so very
        little work is spent on padding. Sorting by characters instead nearly doubled the work,
        because emoji and some scripts take several tokens per character.

        The 8-bit model picks its activation scale per batch, so with batches larger than 1 a
        comment's label can depend on the other comments in its batch (about 4% of validation
        comments change between groupings; macro F1 moves by about 0.004 either way). With
        batch_size=1 every comment always gets the same label.
        """
        return (self._logits(comments).argmax(axis=-1) - 1).tolist()  # model 0/1/2 -> app -1/0/1

    def predict_proba(self, comments):
        """Probabilities for negative, neutral and positive (model order 0/1/2), one row per comment."""
        logits = self._logits(comments)
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)

    def _logits(self, comments):
        texts = [preprocess(c) for c in comments]
        logits_out = np.zeros((len(texts), 3), dtype=np.float32)
        if not texts:
            return logits_out
        encodings = self.tokenizer.encode_batch(texts)
        lengths = np.array([len(e.ids) for e in encodings])
        order = np.argsort(lengths, kind="stable")
        for start in range(0, len(texts), self.batch_size):
            idx = order[start:start + self.batch_size]
            width = int(lengths[idx].max())
            input_ids = np.full((len(idx), width), self.pad_id, dtype=np.int64)
            attention_mask = np.zeros((len(idx), width), dtype=np.int64)
            for row, i in enumerate(idx):
                input_ids[row, :lengths[i]] = encodings[i].ids
                attention_mask[row, :lengths[i]] = 1
            logits_out[idx] = self.session.run(["logits"], {"input_ids": input_ids, "attention_mask": attention_mask})[0]
        return logits_out
