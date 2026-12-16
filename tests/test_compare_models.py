import numpy as np
import pytest

pytest.importorskip("sklearn")
from scripts.compare_models import bootstrap, batches_by_length, metrics


def test_batches_cover_every_comment_once_shortest_first():
    texts = ["x" * n for n in [50, 3, 20, 7] * 20]
    seen = []
    lengths = []
    for idx, chunk in batches_by_length(texts):
        assert len(chunk) <= 32
        seen.extend(idx.tolist())
        lengths.extend(len(t) for t in chunk)
    assert sorted(seen) == list(range(len(texts)))
    assert lengths == sorted(lengths)


def test_metrics_use_model_labels():
    m = metrics([0, 1, 2, 2], [0, 1, 2, 1])
    assert m["accuracy"] == 0.75 and m["recall_negative"] == 1.0 and m["recall_positive"] == 0.5


def test_bootstrap_intervals_contain_the_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    good = np.where(rng.random(300) < 0.8, y, (y + 1) % 3)
    bad = np.where(rng.random(300) < 0.5, y, (y + 1) % 3)
    ci = bootstrap(y, {"bad": bad, "good": good}, baseline="bad")
    assert ci["good"]["accuracy"][0] <= (good == y).mean() <= ci["good"]["accuracy"][1]
    assert ci["bad"]["macro_f1_vs_baseline"] == [0.0, 0.0]
    assert ci["good"]["macro_f1_vs_baseline"][0] > 0
