"""Stage 3: fit the TF-IDF vectorizer and the LightGBM model."""
import pickle

import lightgbm as lgb
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils import ROOT, get_logger, load_params

logger = get_logger("model_building")


def main():
    p = load_params()["model_building"]
    train = pd.read_csv(ROOT / "data" / "interim" / "train_processed.csv").fillna("")

    vectorizer = TfidfVectorizer(max_features=p["max_features"], ngram_range=tuple(p["ngram_range"]))
    X_train = vectorizer.fit_transform(train["clean_comment"].values)
    y_train = train["category"].values
    logger.info("TF-IDF matrix: %s", X_train.shape)

    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        metric="multi_logloss",
        is_unbalance=True,
        class_weight="balanced",
        reg_alpha=0.1,
        reg_lambda=0.1,
        learning_rate=p["learning_rate"],
        max_depth=p["max_depth"],
        n_estimators=p["n_estimators"],
    )
    model.fit(X_train, y_train)

    with open(ROOT / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open(ROOT / "lgbm_model.pkl", "wb") as f:
        pickle.dump(model, f)
    logger.info("Saved lgbm_model.pkl and tfidf_vectorizer.pkl")


if __name__ == "__main__":
    main()
