"""Small helpers shared by the pipeline scripts."""
import logging
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    return logging.getLogger(name)


def load_params() -> dict:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def mlflow_tracking_uri():
    """The MLflow server from MLFLOW_TRACKING_URI, or None to use the local ./mlruns folder."""
    return os.environ.get("MLFLOW_TRACKING_URI") or None
