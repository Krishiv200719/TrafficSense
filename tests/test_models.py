import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from conftest import ROOT
from trafficsense.data import TARGET
from trafficsense.features import INPUT_COLUMNS, NUMERIC_FEATURES, build_features
from trafficsense.modeling import make_pipeline
from trafficsense.predict import DEFAULT_MODEL_PATH, EXAMPLE_RECORDS, load_bundle, predict
from trafficsense.training import compare_models, prepare_data, save_bundle, select_best, time_series_cv


@pytest.fixture
def small_bundle(raw_small, tmp_path):
    data = prepare_data(raw_small, test_start="2016-02-15")
    reg = make_pipeline(RandomForestRegressor(n_estimators=20, random_state=0)).fit(data.X_train, data.y_train)
    clf = make_pipeline(RandomForestClassifier(n_estimators=20, random_state=0)).fit(data.X_train, data.y_train_cls)
    path = tmp_path / "bundle.joblib"
    save_bundle(path, reg, clf, data, {"regression": "rf", "classification": "rf"})
    return path, data


def test_imputer_fitted_on_training_only(raw_small):
    """Leakage check: learned medians come from the training rows, not train+test."""
    raw = raw_small.copy()
    raw.loc[raw.index[::7], "temp"] = 0.0  # becomes NaN -> imputed
    data = prepare_data(raw, test_start="2016-02-15")
    pipe = make_pipeline(RandomForestRegressor(n_estimators=5, random_state=0)).fit(data.X_train, data.y_train)
    imputer = pipe.named_steps["preprocess"].named_steps["encode"].named_transformers_["numeric"].named_steps["impute"]
    expected = build_features(data.X_train)[NUMERIC_FEATURES].median().to_numpy()
    np.testing.assert_allclose(imputer.statistics_, expected)


def test_cv_folds_are_time_ordered_on_real_training_data(real_raw):
    """TimeSeriesSplit splits by position, so the training frame must be sorted by time for folds to be chronological."""
    from sklearn.model_selection import TimeSeriesSplit
    data = prepare_data(real_raw)
    ts = data.X_train["date_time"].reset_index(drop=True)
    for tr, va in TimeSeriesSplit(5).split(data.X_train):
        assert ts.iloc[tr].max() < ts.iloc[va].min()


def test_compare_and_select(raw_small):
    data = prepare_data(raw_small, test_start="2016-02-15")
    models = {
        "rf": make_pipeline(RandomForestRegressor(n_estimators=10, random_state=0)),
        "rf_tiny": make_pipeline(RandomForestRegressor(n_estimators=10, max_depth=1, random_state=0)),
    }
    table, fitted = compare_models(models, data, "regression", n_splits=3)
    assert set(fitted) == {"rf", "rf_tiny"}
    assert {"CV_RMSE_mean", "MAE", "MSE", "RMSE", "R2"} <= set(table.columns)
    assert select_best(table, "regression") == "rf"
    clf = make_pipeline(RandomForestClassifier(n_estimators=10, random_state=0))
    cv = time_series_cv(clf, data.X_train, data.y_train, "classification", n_splits=3)
    assert cv.shape == (3,) and np.all((0 <= cv) & (cv <= 1))


def test_prediction_matches_training_pipeline(small_bundle):
    path, data = small_bundle
    bundle = load_bundle(path)
    out = predict(data.X_test, bundle)
    np.testing.assert_allclose(out["predicted_volume"], np.round(np.clip(bundle["regressor"].predict(data.X_test), 0, None)))
    assert set(out["predicted_intensity"]) <= {"Low", "Medium", "High"}
    probs = out[[c for c in out.columns if c.startswith("p_")]].sum(axis=1)
    np.testing.assert_allclose(probs, 1, atol=0.01)


def test_prediction_handles_unseen_and_missing_values(small_bundle):
    path, _ = small_bundle
    rec = dict(EXAMPLE_RECORDS[0], weather_main="Volcanic Ash", temp=None, rain_1h=9999)
    out = predict([rec], load_bundle(path))
    assert out["predicted_volume"].iloc[0] >= 0


def test_bundle_loads_in_fresh_process(small_bundle, tmp_path):
    """Independence check: a brand-new Python process loads the file and gets identical predictions."""
    path, data = small_bundle
    X = data.X_test.head(50)
    X.to_csv(tmp_path / "in.csv", index=False)
    expected = predict(X, load_bundle(path))
    subprocess.run(
        [sys.executable, "-m", "trafficsense.predict", "--model", str(path),
         "--input", str(tmp_path / "in.csv"), "--output", str(tmp_path / "out.csv")],
        cwd=ROOT, check=True, capture_output=True,
    )
    got = pd.read_csv(tmp_path / "out.csv")
    np.testing.assert_array_equal(got["predicted_volume"], expected["predicted_volume"])
    np.testing.assert_array_equal(got["predicted_intensity"], expected["predicted_intensity"])


def test_saved_project_model(real_raw):
    """The committed model artifact loads standalone and reproduces its own test metrics."""
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("run `python -m trafficsense.training` first")
    code = (
        "import json; from trafficsense.predict import load_bundle, predict, EXAMPLE_RECORDS;"
        "b = load_bundle(); print(json.dumps(predict(EXAMPLE_RECORDS, b).to_dict('list')))"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, capture_output=True, text=True)
    out = json.loads(res.stdout)
    assert len(out["predicted_volume"]) == 3
    weekday_rush, sunday_3am = out["predicted_volume"][:2]
    assert weekday_rush > 4000 and sunday_3am < 1000

    from trafficsense.evaluation import regression_metrics
    data = prepare_data(real_raw)
    bundle = load_bundle()
    assert bundle["thresholds"] == data.thresholds.to_dict()
    summary = json.loads((ROOT / "reports" / "summary.json").read_text())
    m = regression_metrics(data.y_test, bundle["regressor"].predict(data.X_test))
    assert m["RMSE"] == pytest.approx(summary["test_metrics"]["regression"]["RMSE"], rel=1e-6)
    assert bundle["test_period"][0] >= "2017-10-01" and bundle["train_period"][1] < "2017-10-01"


def test_model_usable_from_any_directory(small_bundle, tmp_path):
    """The saved pipeline references trafficsense.features, so the package must be installed, not just on cwd."""
    path, data = small_bundle
    data.X_test.head(5).to_csv(tmp_path / "in.csv", index=False)
    res = subprocess.run([sys.executable, "-m", "trafficsense.predict", "--model", str(path), "--input", "in.csv"],
                         cwd=tmp_path, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "predicted_volume" in res.stdout


def test_cli_reports_missing_model_cleanly(tmp_path):
    res = subprocess.run([sys.executable, "-m", "trafficsense.predict", "--example", "--model", str(tmp_path / "x.joblib")],
                         cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 2 and "model file not found" in res.stderr and "Traceback" not in res.stderr


def test_target_is_not_an_input():
    assert TARGET not in INPUT_COLUMNS


def test_real_model_outputs_are_valid(real_raw):
    """Shipped bundle on the whole test year: finite non-negative volumes, proper probabilities,
    class = most probable class, and served predictions equal the evaluated ones."""
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("no saved model")
    data = prepare_data(real_raw)
    bundle = load_bundle()
    raw_pred = bundle["regressor"].predict(data.X_test)
    assert np.isfinite(raw_pred).all() and (raw_pred >= 0).all()   # so clipping in predict() changes nothing
    proba = bundle["classifier"].predict_proba(data.X_test)
    assert ((proba >= 0) & (proba <= 1)).all() and np.allclose(proba.sum(axis=1), 1)
    classes = bundle["classifier"].classes_
    assert set(classes) == {"Low", "Medium", "High"}
    np.testing.assert_array_equal(classes[proba.argmax(axis=1)], bundle["classifier"].predict(data.X_test))
    out = predict(data.X_test, bundle)
    np.testing.assert_array_equal(out["predicted_volume"], np.round(raw_pred).astype(int))


def test_real_model_survives_serialization_roundtrip(real_raw, tmp_path):
    """dump -> load in a brand-new process -> identical predictions on raw test rows read back from CSV."""
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("no saved model")
    import joblib
    bundle = load_bundle()
    copy = tmp_path / "copy.joblib"
    joblib.dump(bundle, copy, compress=3)
    data = prepare_data(real_raw)
    data.X_test.to_csv(tmp_path / "x.csv", index=False)
    expected = predict(data.X_test, bundle)
    subprocess.run([sys.executable, "-m", "trafficsense.predict", "--model", str(copy), "--input", "x.csv",
                    "--output", "y.csv"], cwd=tmp_path, check=True, capture_output=True)
    got = pd.read_csv(tmp_path / "y.csv")
    np.testing.assert_array_equal(got["predicted_volume"], expected["predicted_volume"])
    np.testing.assert_array_equal(got["predicted_intensity"], expected["predicted_intensity"])
    # predict() rounds probabilities to 3 decimals. The random forest's parallel averaging varies by ~1e-16
    # between runs, which can flip a value lying exactly on a rounding boundary by 0.001.
    np.testing.assert_allclose(got[["p_Low", "p_Medium", "p_High"]], expected[["p_Low", "p_Medium", "p_High"]],
                               rtol=0, atol=0.001 + 1e-9)
