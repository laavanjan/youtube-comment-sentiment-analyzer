"""Stage 5: register the model in the MLflow Model Registry.

Needs an MLflow server, so it is skipped (with a message) when
MLFLOW_TRACKING_URI isn't set. Any error while registering stops the pipeline.
"""
import json

import mlflow

from src.utils import ROOT, get_logger, mlflow_tracking_uri

logger = get_logger("model_registration")
MODEL_NAME = "yt_chrome_plugin_model"


def main():
    uri = mlflow_tracking_uri()
    if not uri:
        logger.warning("MLFLOW_TRACKING_URI isn't set, so the model was not registered.")
        return

    info = json.loads((ROOT / "experiment_info.json").read_text())
    if info.get("tracking_uri") != uri:
        raise RuntimeError("experiment_info.json was logged to a different MLflow server. Run model_evaluation again.")

    mlflow.set_tracking_uri(uri)
    version = mlflow.register_model(f"runs:/{info['run_id']}/{info['model_path']}", MODEL_NAME)
    mlflow.tracking.MlflowClient().transition_model_version_stage(
        name=MODEL_NAME, version=version.version, stage="Staging"
    )
    logger.info("Registered %s version %s and moved it to Staging", MODEL_NAME, version.version)


if __name__ == "__main__":
    main()
