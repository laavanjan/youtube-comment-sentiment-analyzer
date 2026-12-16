"""Stage 2: clean the comment text with the same function the API uses."""
import pandas as pd

from src.text_cleaning import clean_comment
from src.utils import ROOT, get_logger

logger = get_logger("data_preprocessing")


def normalize_text(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["clean_comment"] = df["clean_comment"].fillna("").astype(str).map(clean_comment)
    return df


def main():
    raw, interim = ROOT / "data" / "raw", ROOT / "data" / "interim"
    interim.mkdir(parents=True, exist_ok=True)
    for name in ("train", "test"):
        df = normalize_text(pd.read_csv(raw / f"{name}.csv"))
        df.to_csv(interim / f"{name}_processed.csv", index=False, lineterminator="\n")
        logger.info("Cleaned %d %s rows", len(df), name)


if __name__ == "__main__":
    main()
