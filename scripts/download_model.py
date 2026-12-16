"""Download the fine-tuned 8-bit ONNX model from Hugging Face and check its SHA-256.

    python -m scripts.download_model

Writes models/onnx/model_int8.onnx and models/onnx/tokenizer.json, the two files the
onnx backend needs. A file that is already there with the right hash is kept. A download
with the wrong hash is deleted and the script exits with an error, so a changed or
corrupted model is never served.

Settings (environment variables):
  HF_MODEL_REPO      Hugging Face model repo, owner/name
  HF_MODEL_REVISION  commit to download (pin this; "main" follows the latest upload)
  ONNX_MODEL_DIR     where to write the files (default models/onnx)
"""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "Laavanjan/youtube-comment-sentiment-roberta-onnx")
HF_MODEL_REVISION = os.environ.get("HF_MODEL_REVISION", "9f286343eb2f35fc8b74eddec14fc58fa256da8e")
ONNX_MODEL_DIR = ROOT / os.environ.get("ONNX_MODEL_DIR", "models/onnx")

# The files the Phase 3 comparison scored (results/comparison.json).
FILES = {
    "model_int8.onnx": "41974efa81aa0cb9a0e24e272454147b2156e0b324bf9f10d274b4128a33cd1a",
    "tokenizer.json": "4bf7b274c877a8143bc7f24e0423191a4250428c4e78055a77b921f61efc367d",
}
CHUNK = 1 << 20


class ChecksumMismatch(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_url(repo: str, revision: str, name: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{name}"


def download(url: str, target: Path, expected_sha256: str) -> None:
    """Download to a temporary file, check the hash, then move it into place."""
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as out:
            for chunk in iter(lambda: response.read(CHUNK), b""):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != expected_sha256:
            raise ChecksumMismatch(f"{target.name}: expected SHA-256 {expected_sha256}, got {digest.hexdigest()}")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def main(repo: str = HF_MODEL_REPO, revision: str = HF_MODEL_REVISION, folder: Path = ONNX_MODEL_DIR) -> int:
    if not repo:
        print("Set HF_MODEL_REPO to the Hugging Face model repo (owner/name).", file=sys.stderr)
        return 1
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        target = folder / name
        if target.exists() and sha256_of(target) == expected:
            print(f"{name}: already present, hash OK")
            continue
        print(f"{name}: downloading from {repo}@{revision}")
        try:
            download(file_url(repo, revision, name), target, expected)
        except ChecksumMismatch as e:
            print(f"Error: {e}. The file was not kept.", file=sys.stderr)
            return 1
        print(f"{name}: hash OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
