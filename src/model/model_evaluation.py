"""Stage 4: score the model on the held-out Reddit test set.

Metrics are always saved to results/lightgbm_reddit.json. The run is also logged
to MLflow: to the server in MLFLOW_TRACKING_URI if it is set, otherwise to a
local ./mlruns folder, so no server is needed.
"""
import json
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import seaborn as sns
from mlflow.models import infer_signature

from src.model.metrics import NAMES, classification_metrics
from src.utils import ROOT, get_logger, load_params, mlflow_tracking_uri

logger = get_logger("model_evaluation")
RESULTS = ROOT / "results"


def save_confusion_matrix(matrix, path):
    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=NAMES, yticklabels=NAMES)
    plt.title("LightGBM on the Reddit test set")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    params = load_params()
    with open(ROOT / "lgbm_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(ROOT / "tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    test = pd.read_csv(ROOT / "data" / "interim" / "test_processed.csv").fillna("")
    X_test = vectorizer.transform(test["clean_comment"].values)
    metrics = classification_metrics(test["category"].values, model.predict(X_test))
    metrics.update({"model": "LightGBM + TF-IDF", "test_set": "Reddit comments (data/raw/test.csv)"})

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "lightgbm_reddit.json").write_text(json.dumps(metrics, indent=2) + "\n")
    cm_path = RESULTS / "confusion_matrix_lightgbm_reddit.png"
    save_confusion_matrix(metrics["confusion_matrix"]["matrix"], cm_path)
    logger.info("accuracy %.4f, macro F1 %.4f", metrics["accuracy"], metrics["macro_f1"])

    uri = mlflow_tracking_uri()
    if uri:
        mlflow.set_tracking_uri(uri)
    logger.info("Logging to MLflow at %s", uri or "./mlruns (local)")
    mlflow.set_experiment("dvc-pipeline-runs")
    with mlflow.start_run() as run:
        for key, value in params.items():
            mlflow.log_param(key, value)
        input_example = pd.DataFrame(X_test[:5].toarray(), columns=vectorizer.get_feature_names_out())
        signature = infer_signature(input_example, model.predict(X_test[:5]))
        mlflow.sklearn.log_model(model, "lgbm_model", signature=signature, input_example=input_example)
        mlflow.log_artifact(str(ROOT / "tfidf_vectorizer.pkl"))
        mlflow.log_artifact(str(cm_path))
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, float)})
        mlflow.set_tags({"model_type": "LightGBM", "task": "Sentiment Analysis", "dataset": "Reddit comments"})

        with open(ROOT / "experiment_info.json", "w", encoding="utf-8") as f:
            json.dump({"run_id": run.info.run_id, "model_path": "lgbm_model", "tracking_uri": uri}, f, indent=4)


if __name__ == "__main__":
    main()
