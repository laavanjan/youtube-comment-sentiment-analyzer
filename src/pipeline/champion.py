"""Model versions in S3, and which one is live ("champion").

  models/<version>/manifest.json      files and SHA-256 hashes, parent version, metrics
  models/<version>/model_int8.onnx    what the API runs
  models/<version>/tokenizer.json
  models/<version>/pytorch/...        full-precision weights that the next training starts from
  models/champion.json                {"version", "promoted_at", "reason", "history": [...]}

    python -m src.pipeline.champion show
    python -m src.pipeline.champion rollback --reason "..."

The API (flask_api/main.py) loads the champion when CHAMPION_URI points at models/champion.json.
Promoting or rolling back also updates the Lambda function's description, which makes Lambda
start fresh copies that load the new champion.
"""
import argparse
import json
import os
from pathlib import Path

from src.pipeline.store import Store, sha256_file, utc_now

POINTER_KEY = "models/champion.json"
LAMBDA_FUNCTION = os.environ.get("LAMBDA_FUNCTION", "yt-sentiment-api")
ONNX_FILES = ("model_int8.onnx", "tokenizer.json")


class ChecksumMismatch(Exception):
    pass


def read_pointer(store):
    return store.get_json(POINTER_KEY)


def manifest(store, version):
    return store.get_json(f"models/{version}/manifest.json")


def upload_version(store, version, onnx_dir, pytorch_dir, parent, extra=None):
    """Upload a new version's files and its manifest. Returns the manifest."""
    files = {}
    for name in ONNX_FILES:
        path = Path(onnx_dir) / name
        files[name] = sha256_file(path)
        store.upload_file(path, f"models/{version}/{name}")
    for path in sorted(Path(pytorch_dir).iterdir()):
        if path.is_file():
            files[f"pytorch/{path.name}"] = sha256_file(path)
            store.upload_file(path, f"models/{version}/pytorch/{path.name}")
    info = {"version": version, "created_at": utc_now().isoformat(timespec="seconds"), "parent": parent,
            "files": files, **(extra or {})}
    store.put_json(f"models/{version}/manifest.json", info)
    return info


def download_version(store, version, dest, pytorch=False):
    """Download a version's ONNX files (and optionally its PyTorch weights) into dest, checking
    every hash. Files already there with the right hash are kept. Returns dest."""
    dest = Path(dest)
    info = manifest(store, version)
    if info is None:
        raise FileNotFoundError(f"models/{version}/manifest.json is missing")
    for name, sha in info["files"].items():
        if name.startswith("pytorch/") and not pytorch:
            continue
        path = dest / name
        if path.exists() and sha256_file(path) == sha:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        store.download_file(f"models/{version}/{name}", part)
        if sha256_file(part) != sha:
            part.unlink()
            raise ChecksumMismatch(f"models/{version}/{name} doesn't match its manifest")
        part.replace(path)
    return dest


def set_champion(store, version, reason, lambda_client=None):
    """Make version live. Keeps the earlier champions in "history" (newest first)."""
    if manifest(store, version) is None:
        raise FileNotFoundError(f"models/{version}/manifest.json is missing")
    old = read_pointer(store)
    history = []
    if old:
        history = [{k: old[k] for k in ("version", "promoted_at", "reason")}] + old.get("history", [])
    pointer = {"version": version, "promoted_at": utc_now().isoformat(timespec="seconds"),
               "reason": reason, "history": history[:20]}
    store.put_json(POINTER_KEY, pointer)
    restart_api(version, lambda_client)
    return pointer


def rollback(store, reason, lambda_client=None):
    """Make the previous champion live again. Returns its version."""
    pointer = read_pointer(store)
    if not pointer or not pointer.get("history"):
        raise RuntimeError("There is no earlier champion to go back to.")
    previous = pointer["history"][0]["version"]
    set_champion(store, previous, f"rollback from {pointer['version']}: {reason}", lambda_client)
    return previous


def restart_api(version, lambda_client=None):
    """Lambda starts fresh copies (which load the new champion) after any configuration change."""
    if lambda_client is False:  # tests and local runs without Lambda
        return
    if lambda_client is None:
        import boto3

        lambda_client = boto3.client("lambda", region_name=os.environ.get("AWS_REGION", "us-east-1"))
    lambda_client.update_function_configuration(FunctionName=LAMBDA_FUNCTION,
                                                Description=f"champion {version}")


def load_champion(uri, cache_root="/tmp/champion"):
    """For the API: download the champion named by s3://bucket/models/champion.json.
    Returns (model_dir, version)."""
    if not uri.startswith("s3://") or not uri.endswith("/" + POINTER_KEY):
        raise ValueError(f"CHAMPION_URI must look like s3://<bucket>/{POINTER_KEY}")
    store = Store(bucket=uri[len("s3://"):].split("/", 1)[0])
    pointer = read_pointer(store)
    if not pointer:
        raise RuntimeError(f"{uri} doesn't exist")
    version = pointer["version"]
    return download_version(store, version, Path(cache_root) / version), version


def main():
    parser = argparse.ArgumentParser(description="Show the live model, or roll back to the previous one.")
    parser.add_argument("action", choices=["show", "rollback"])
    parser.add_argument("--reason", default="manual")
    args = parser.parse_args()
    store = Store()
    if args.action == "rollback":
        print(f"Rolled back to {rollback(store, args.reason)}")
    print(json.dumps(read_pointer(store), indent=2))


if __name__ == "__main__":
    main()
