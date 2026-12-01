"""Metrics checked against hand-written formulas, not just against sklearn."""
import numpy as np
import pytest

from trafficsense.evaluation import classification_metrics, confusion_frame, regression_metrics

LABELS = ["Low", "Medium", "High"]


def test_regression_metrics_match_formulas():
    rng = np.random.default_rng(3)
    y = rng.uniform(0, 7000, 500)
    p = y + rng.normal(0, 300, 500)
    m = regression_metrics(y, p)
    err = y - p
    assert m["MAE"] == pytest.approx(np.mean(np.abs(err)))
    assert m["MSE"] == pytest.approx(np.mean(err**2))
    assert m["RMSE"] == pytest.approx(np.sqrt(np.mean(err**2)))
    assert m["R2"] == pytest.approx(1 - np.sum(err**2) / np.sum((y - y.mean()) ** 2))


def test_perfect_regression():
    y = np.array([1.0, 2.0, 3.0])
    assert regression_metrics(y, y) == {"MAE": 0, "MSE": 0, "RMSE": 0, "R2": 1}


def test_classification_metrics_match_formulas():
    rng = np.random.default_rng(4)
    y = rng.choice(LABELS, 400)
    p = np.where(rng.random(400) < 0.7, y, rng.choice(LABELS, 400))
    m = classification_metrics(y, p)
    prec, rec, f1 = [], [], []
    for c in LABELS:
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        pr, rc = tp / (tp + fp), tp / (tp + fn)
        prec.append(pr), rec.append(rc), f1.append(2 * pr * rc / (pr + rc))
    assert m["Accuracy"] == pytest.approx(np.mean(y == p))
    assert m["Precision"] == pytest.approx(np.mean(prec))
    assert m["Recall"] == pytest.approx(np.mean(rec))
    assert m["F1"] == pytest.approx(np.mean(f1))
    assert m["Recall_High"] == pytest.approx(rec[2])


def test_confusion_frame_layout():
    y = np.array(["Low", "Low", "High", "Medium"])
    p = np.array(["Low", "High", "High", "Low"])
    cm = confusion_frame(y, p)
    assert cm.loc["true Low", "pred Low"] == 1
    assert cm.loc["true Low", "pred High"] == 1
    assert cm.loc["true Medium", "pred Low"] == 1
    assert cm.loc["true High", "pred High"] == 1
    assert cm.to_numpy().sum() == 4
