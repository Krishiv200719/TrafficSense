import numpy as np
import pytest

from trafficsense.data import TARGET
from trafficsense.intensity import IntensityThresholds, derive_thresholds, to_intensity
from trafficsense.training import prepare_data


def test_thresholds_are_training_tertiles():
    v = np.arange(1, 301)
    t = derive_thresholds(v)
    assert t.lower == pytest.approx(np.quantile(v, 1 / 3))
    assert t.upper == pytest.approx(np.quantile(v, 2 / 3))
    labels = to_intensity(v, t)
    counts = {k: (labels == k).sum() for k in ("Low", "Medium", "High")}
    assert all(95 <= c <= 105 for c in counts.values())


def test_boundary_semantics():
    t = IntensityThresholds(1000, 4000)
    got = to_intensity([0, 999.9, 1000, 3999, 4000, 7000], t)
    assert list(got) == ["Low", "Low", "Medium", "Medium", "High", "High"]


def test_invalid_inputs():
    with pytest.raises(ValueError):
        IntensityThresholds(5, 5)
    with pytest.raises(ValueError):
        derive_thresholds([])
    with pytest.raises(ValueError):
        to_intensity([np.nan], IntensityThresholds(1, 2))


def test_thresholds_ignore_test_period(raw_small):
    """Leakage check: changing every test-period target must not move the thresholds."""
    a = prepare_data(raw_small, test_start="2016-02-15")
    raw_changed = raw_small.copy()
    late = raw_changed["date_time"] >= "2016-02-15"
    raw_changed.loc[late, TARGET] = raw_changed.loc[late, TARGET] * 10
    b = prepare_data(raw_changed, test_start="2016-02-15")
    assert a.thresholds == b.thresholds
    assert a.thresholds == derive_thresholds(a.train[TARGET])


def test_real_thresholds(real_raw):
    d = prepare_data(real_raw)
    assert d.thresholds == derive_thresholds(d.train[TARGET])
    share = {k: np.mean(d.y_train_cls == k) for k in ("Low", "Medium", "High")}
    assert all(abs(s - 1 / 3) < 0.01 for s in share.values())
