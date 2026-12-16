"""Stage 1: download the Reddit comments and split them into train and test sets."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import ROOT, get_logger, load_params

# Pinned to a commit so the train/test split can't change underneath us.
DATA_URL = ("https://raw.githubusercontent.com/Himanshu-1703/reddit-sentiment-analysis/"
            "f3dec79df635ddffb8390a5c5ee0427e136fa1ee/data/reddit.csv")

logger = get_logger("data_ingestion")


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop missing values, duplicates and empty comments."""
    df = df.dropna().drop_duplicates()
    return df[df["clean_comment"].str.strip() != ""]


def main():
    test_size = load_params()["data_ingestion"]["test_size"]
    df = preprocess_data(pd.read_csv(DATA_URL))
    train, test = train_test_split(df, test_size=test_size, random_state=42)

    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    train.to_csv(raw / "train.csv", index=False, lineterminator="\n")
    test.to_csv(raw / "test.csv", index=False, lineterminator="\n")
    logger.info("Saved %d train and %d test rows to %s", len(train), len(test), raw)


if __name__ == "__main__":
    main()
