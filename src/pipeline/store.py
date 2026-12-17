"""The pipeline's S3 bucket, and its keys from the environment or AWS Parameter Store.

Bucket layout:
  comments/YYYY-MM-DD/HHMMSS.jsonl   collected comments (deleted after 29 days by a bucket rule)
  labels/YYYY-MM-DD/HHMMSS.jsonl     Gemini's labels for some of them (also deleted after 29 days)
  models/<version>/...               model versions (kept), see champion.py
  models/champion.json               which version is live
"""
import hashlib
import json
import os
from datetime import datetime, timezone

REGION = os.environ.get("AWS_REGION", "us-east-1")
BUCKET = os.environ.get("PIPELINE_BUCKET", "yt-sentiment-pipeline-539247461818")


class Store:
    """A thin wrapper around an S3 client, so tests can pass a fake one."""

    def __init__(self, client=None, bucket=BUCKET):
        if client is None:
            import boto3

            client = boto3.client("s3", region_name=REGION)
        self.client, self.bucket = client, bucket

    def put_bytes(self, key, data, content_type="application/octet-stream"):
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    def get_bytes(self, key):
        return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def put_json(self, key, value):
        self.put_bytes(key, json.dumps(value, indent=2, ensure_ascii=False).encode("utf-8"), "application/json")

    def get_json(self, key, default=None):
        try:
            return json.loads(self.get_bytes(key))
        except self.client.exceptions.NoSuchKey:
            return default

    def put_jsonl(self, key, rows):
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        self.put_bytes(key, body.encode("utf-8"), "application/x-ndjson")

    def get_jsonl(self, key):
        return [json.loads(line) for line in self.get_bytes(key).decode("utf-8").splitlines() if line.strip()]

    def list_keys(self, prefix):
        """All keys under prefix, oldest name first."""
        keys, token = [], None
        while True:
            kwargs = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                kwargs["ContinuationToken"] = token
            page = self.client.list_objects_v2(**kwargs)
            keys += [o["Key"] for o in page.get("Contents", [])]
            if not page.get("IsTruncated"):
                return sorted(keys)
            token = page["NextContinuationToken"]

    def upload_file(self, path, key):
        self.client.upload_file(str(path), self.bucket, key)

    def download_file(self, key, path):
        self.client.download_file(self.bucket, key, str(path))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now():
    return datetime.now(timezone.utc)


def run_key(prefix, now=None):
    """comments/2026-12-17/031500.jsonl style keys, one per run."""
    now = now or utc_now()
    return f"{prefix}/{now:%Y-%m-%d}/{now:%H%M%S}.jsonl"


def get_secret(env_name, parameter_name, ssm_client=None):
    """A key from the environment (local runs, .env) or else from Parameter Store (GitHub
    Actions). Never print the result."""
    value = os.environ.get(env_name, "").strip()
    if value:
        return value
    if ssm_client is None:
        import boto3

        ssm_client = boto3.client("ssm", region_name=REGION)
    return ssm_client.get_parameter(Name=parameter_name, WithDecryption=True)["Parameter"]["Value"]
