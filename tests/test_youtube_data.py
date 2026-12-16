import ast
import json
from pathlib import Path

import pandas as pd
import pytest

from src import youtube_data as yd

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "9_finetune_roberta.ipynb"
RULES = ["preprocess", "strip_handles_and_links", "dedup_key", "split_of", "_is_latin", "keep_language"]
SETTINGS = ["DATASET", "DATASET_FILE", "DATASET_REVISION", "SEED", "N_TRAIN_PER_CLASS", "N_VAL", "LABEL2ID"]


def notebook_cells():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            yield "\n".join(l for l in src.split("\n") if not l.lstrip().startswith("%"))


def top_level(source):
    """name -> AST dump for every function and simple assignment in the source."""
    out = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            out[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = ast.dump(node.value)
    return out


def test_notebook_uses_the_same_rules_and_settings():
    notebook = {}
    for cell in notebook_cells():
        notebook.update(top_level(cell))
    module = top_level(Path(yd.__file__).read_text(encoding="utf-8"))
    for name in RULES + SETTINGS + ["HANDLE_RE", "URL_RE", "LANG_ID"]:
        assert name in notebook, f"{name} is missing from the notebook"
        assert notebook[name] == module[name], f"{name} differs between the notebook and src/youtube_data.py"


def test_preprocess():
    assert yd.preprocess("@Some-One thanks!! https://youtu.be/x") == "@user thanks!! http"
    assert yd.preprocess("line one\n@bob line two") == "line one\n@user line two"
    assert yd.preprocess("mail me@x.com") == "mail me@x.com"


def test_keep_language():
    assert yd.keep_language("\U0001F602\U0001F602\U0001F525")          # emoji only
    assert yd.keep_language("lol nice")                                 # short
    assert yd.keep_language("I really did not like this video at all")
    assert not yd.keep_language("Que video tan bueno, me encantó muchísimo")
    assert not yd.keep_language("बहुत अच्छा वीडियो")


def test_split_is_stable():
    assert yd.split_of("mcY4M9gjtsI") == yd.split_of("mcY4M9gjtsI")
    shares = pd.Series([yd.split_of(f"video{i:06d}") for i in range(20000)]).value_counts(normalize=True)
    assert abs(shares["test"] - 0.10) < 0.01 and abs(shares["val"] - 0.10) < 0.01


def test_clean_and_split_on_a_small_example():
    rows = [
        ("c3", "v1", "Great video", "Positive"),
        ("c1", "v2", "great   VIDEO", "Positive"),        # duplicate text; c1 sorts first, so it stays
        ("c2_aug", "v1", "synthetic", "Negative"),         # augmented
        ("c4", "v3", "   ", "Neutral"),                    # empty
        ("c5", "v3", "@someone http://x.y", "Neutral"),    # empty once usernames and links are removed
        ("c6", "v4", "nice", "Unknown"),                   # not a valid label
    ] + [(f"d{i}", f"vid{i % 50}", f"comment number {i}", "Neutral") for i in range(500)]
    df = pd.DataFrame(rows, columns=["CommentID", "VideoID", "CommentText", "Sentiment"])
    report = {}
    out = yd.clean_and_split(df, report)
    assert "c2_aug" not in set(out["CommentID"])
    assert not {"c4", "c5", "c6", "c3"} & set(out["CommentID"])
    assert "c1" in set(out["CommentID"])
    assert out.groupby("VideoID")["split"].nunique().max() == 1   # a video never spans two splits
    assert report["rows_after_dedup"] == len(out)


@pytest.mark.skipif(not (ROOT / "data" / "youtube" / "test.csv").exists(),
                    reason="run python -m scripts.prepare_youtube_data first")
def test_no_video_appears_in_two_splits():
    splits = {s: pd.read_csv(ROOT / "data" / "youtube" / f"{s}.csv", dtype=str) for s in ("train", "val", "test")}
    videos = {s: set(df["VideoID"]) for s, df in splits.items()}
    assert not videos["train"] & videos["val"]
    assert not videos["train"] & videos["test"]
    assert not videos["val"] & videos["test"]
    for s, df in splits.items():
        assert {yd.split_of(v) for v in videos[s]} == {s}
    assert len(splits["train"]) == 3 * yd.N_TRAIN_PER_CLASS
    assert len(splits["val"]) == yd.N_VAL and len(splits["test"]) == yd.N_TEST


@pytest.mark.skipif(not (ROOT / "data" / "human_test" / "key.csv").exists(), reason="human test set not exported yet")
def test_human_test_set_comes_from_the_test_split():
    key = pd.read_csv(ROOT / "data" / "human_test" / "key.csv", dtype=str)
    to_label = pd.read_csv(ROOT / "data" / "human_test" / "to_label.csv", encoding="utf-8-sig", dtype=str,
                           keep_default_na=False)
    assert list(to_label.columns) == ["id", "text", "label"]
    assert len(to_label) == 500 and (to_label["label"] == "").all()
    assert to_label["id"].tolist() == key["id"].tolist()
    test_path = ROOT / "data" / "youtube" / "test.csv"
    if test_path.exists():
        test = pd.read_csv(test_path, dtype=str)
        assert set(key["CommentID"]) <= set(test["CommentID"])
        counts = test.set_index("CommentID").loc[key["CommentID"], "Sentiment"].value_counts()
        assert counts.max() - counts.min() <= 1        # balanced across the dataset's labels


def test_training_code_never_reads_the_human_test_set():
    training_files = [*(ROOT / "src").rglob("*.py"), NOTEBOOK, ROOT / "dvc.yaml"]
    for path in training_files:
        text = path.read_text(encoding="utf-8")
        assert "human_test" not in text, f"{path.relative_to(ROOT)} mentions the human test set"
    # The notebook drops the test split before reading any text
    assert 'pool = df[df["split"].isin(["train", "val"])]' in NOTEBOOK.read_text(encoding="utf-8").replace('\\"', '"')
