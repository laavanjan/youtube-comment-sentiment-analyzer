import pandas as pd
import pytest

from scripts.check_labels import agreement_report, check, normalise_label


@pytest.mark.parametrize("value, expected", [
    ("negative", 0), ("Negative ", 0), ("neg", 0), ("-1", 0), ("-1.0", 0),
    ("neutral", 1), ("NEU", 1), ("0", 1),
    ("positive", 2), ("pos", 2), ("1", 2), ("1.0", 2),
    ("", None), ("2", None), ("good", None), ("nan", None),
])
def test_normalise_label(value, expected):
    assert normalise_label(value) == expected


ORIGINAL = pd.DataFrame({"id": [1, 2, 3], "text": ["a", "b", "c"]})


def labels(rows):
    return pd.DataFrame(rows, columns=["id", "text", "label"]).astype(str)


def test_valid_file_has_no_problems():
    problems, valid = check(labels([(1, "a", "pos"), (2, "b", "neutral"), (3, "c", "-1")]), ORIGINAL)
    assert problems == []
    assert valid["label"].tolist() == [2, 1, 0]


def test_reports_missing_empty_invalid_and_duplicate():
    problems, _ = check(labels([(1, "a", "pos"), (1, "a", "pos"), (2, "b", "maybe")]), ORIGINAL)
    text = " ".join(problems)
    assert "more than once" in text and "missing" in text and "aren't negative" in text

    problems, valid = check(labels([(1, "a", "pos"), (2, "b", ""), (3, "c", "neg")]), ORIGINAL)
    assert any("no label yet" in p for p in problems)
    assert int(valid["label"].notna().sum()) == 2


def test_missing_columns():
    problems, valid = check(pd.DataFrame({"id": ["1"], "sentiment": ["pos"]}), ORIGINAL)
    assert valid is None and "label" in problems[0]


def test_agreement_report():
    r = agreement_report(pd.Series([0, 1, 2, 2]), pd.Series([0, 1, 2, 1]))
    assert r["agreement"] == 0.75
    assert r["agreement_by_dataset_label"] == {"negative": 1.0, "neutral": 0.5, "positive": 1.0}
