"""Check the hand labels, then compare them with the dataset's labels.

Run from the repo root:  python -m scripts.check_labels [path to labels.csv]

Lists missing and invalid labels by id and exits with code 1 until all 500 are
valid. Then it writes:
  data/human_test/human_test.csv      the final test set (used by compare_models.py)
  results/human_labels_check.json     how often your labels match the dataset's
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from src.utils import ROOT
from src.youtube_data import LABEL_NAMES

HUMAN_DIR = ROOT / "data" / "human_test"
MIN_AGREEMENT = 0.70
LABEL_VALUES = {
    "negative": 0, "neg": 0, "-1": 0,
    "neutral": 1, "neu": 1, "0": 1,
    "positive": 2, "pos": 2, "1": 2,
}


def normalise_label(value) -> int | None:
    """'Positive', 'pos' and '1' all mean positive. Returns None for anything else."""
    text = str(value).strip().lower()
    if text.endswith(".0"):  # spreadsheets sometimes save 1 as 1.0
        text = text[:-2]
    return LABEL_VALUES.get(text)


def _same_text(a, b) -> bool:
    return " ".join(str(a).split()) == " ".join(str(b).split())


def check(labels: pd.DataFrame, original: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    """Returns (problems, valid labels as id -> 0/1/2)."""
    problems = []
    if not {"id", "label"} <= set(labels.columns):
        return [f"The file needs 'id' and 'label' columns. It has: {', '.join(labels.columns)}"], None

    ids = pd.to_numeric(labels["id"], errors="coerce")
    if ids.isna().any():
        problems.append(f"{int(ids.isna().sum())} rows have an id that isn't a number. Don't edit the id column.")
    labels = labels.assign(id=ids).dropna(subset=["id"]).astype({"id": int})

    expected = set(original["id"])
    duplicated = sorted(labels.loc[labels["id"].duplicated(), "id"].unique())
    missing_rows = sorted(expected - set(labels["id"]))
    unknown = sorted(set(labels["id"]) - expected)
    if duplicated:
        problems.append(f"These ids appear more than once: {duplicated}")
    if missing_rows:
        problems.append(f"{len(missing_rows)} rows are missing (ids {missing_rows[:20]}{' ...' if len(missing_rows) > 20 else ''})")
    if unknown:
        problems.append(f"These ids aren't in to_label.csv: {unknown[:20]}")

    raw = labels["label"].fillna("").astype(str).str.strip()
    empty = labels.loc[raw == "", "id"].tolist()
    parsed = raw.map(normalise_label)
    invalid = [(i, v) for i, v, p in zip(labels["id"], raw, parsed) if v != "" and pd.isna(p)]
    if empty:
        problems.append(f"{len(empty)} comments have no label yet (ids {empty[:20]}{' ...' if len(empty) > 20 else ''})")
    if invalid:
        shown = ", ".join(f"id {i}: '{v}'" for i, v in invalid[:20])
        problems.append(f"{len(invalid)} labels aren't negative, neutral or positive ({shown})")

    if "text" in labels.columns:
        merged = labels.merge(original, on="id", suffixes=("", "_original"))
        changed = merged.loc[[not _same_text(a, b) for a, b in zip(merged["text"], merged["text_original"])], "id"].tolist()
        if changed:
            print(f"Warning: the text of {len(changed)} comments changed (ids {changed[:10]}). "
                  "The original text is used, so this is OK, but check your spreadsheet didn't edit the file.")

    valid = labels.assign(label=parsed)[["id", "label"]]
    return problems, valid


def agreement_report(human: pd.Series, dataset: pd.Series) -> dict:
    matrix = confusion_matrix(dataset, human, labels=[0, 1, 2])
    per_class = {LABEL_NAMES[i]: round(float(matrix[i, i] / matrix[i].sum()), 4) for i in range(3) if matrix[i].sum()}
    return {
        "n": int(len(human)),
        "agreement": round(float((human.values == dataset.values).mean()), 4),
        "cohen_kappa": round(float(cohen_kappa_score(dataset, human)), 4),
        "agreement_by_dataset_label": per_class,
        "confusion_matrix": {"rows_dataset_label_cols_your_label": LABEL_NAMES, "matrix": matrix.tolist()},
        "your_label_counts": {LABEL_NAMES[k]: int(v) for k, v in human.value_counts().sort_index().items()},
    }


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HUMAN_DIR / "labels.csv"
    if not path.exists():
        sys.exit(f"{path} not found. Label data/human_test/to_label.csv and save it as labels.csv "
                 "(see docs/labelling_guide.md).")

    original = pd.read_csv(HUMAN_DIR / "to_label.csv", encoding="utf-8-sig", dtype={"text": str}, keep_default_na=False)
    labels = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    problems, valid = check(labels, original[["id", "text"]])

    if problems:
        done = 0 if valid is None else int(valid["label"].notna().sum())
        print(f"{done} of {len(original)} comments have a valid label.\n")
        print("\n".join(f"- {p}" for p in problems))
        sys.exit(1)

    key = pd.read_csv(HUMAN_DIR / "key.csv", dtype={"CommentID": str})
    test_path = ROOT / "data" / "youtube" / "test.csv"
    if not test_path.exists():
        sys.exit("data/youtube/test.csv is missing. Run: python -m scripts.prepare_youtube_data")
    dataset = pd.read_csv(test_path, dtype={"CommentID": str}).set_index("CommentID")["label"]

    final = original[["id", "text"]].merge(key, on="id").merge(valid.astype({"label": int}), on="id")
    final["dataset_label"] = final["CommentID"].map(dataset).astype(int)
    final = final[["id", "CommentID", "text", "label", "dataset_label"]].sort_values("id")
    final.to_csv(HUMAN_DIR / "human_test.csv", index=False, lineterminator="\n")

    report = agreement_report(final["label"], final["dataset_label"])
    out = ROOT / "results" / "human_labels_check.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")

    print(f"All {len(final)} labels are valid. Saved data/human_test/human_test.csv")
    print(f"Your labels match the dataset's {report['agreement']:.1%} of the time (Cohen's kappa {report['cohen_kappa']:.2f}).")
    print("Agreement by dataset label:", report["agreement_by_dataset_label"])
    if report["agreement"] < MIN_AGREEMENT:
        print(f"\nSTOP: agreement is below {MIN_AGREEMENT:.0%}. Review this before any training or comparison.")


if __name__ == "__main__":
    main()
