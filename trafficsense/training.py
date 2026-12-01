"""End-to-end training: prepare data, compare models, pick the best, save one model bundle.

Model selection uses time-ordered cross-validation on the training period only.
The test year is scored once, after selection, so it stays an honest estimate.

Run from the project root:  python -m trafficsense.training
"""
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit

from .data import PROJECT_ROOT, TARGET, TEST_START, chronological_split, clean_dataset, load_raw
from .evaluation import classification_metrics, regression_metrics
from .features import INPUT_COLUMNS
from .intensity import IntensityThresholds, derive_thresholds, to_intensity
from .modeling import classification_models, regression_models

MODEL_PATH = PROJECT_ROOT / "models" / "trafficsense.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"
CV_SPLITS = 5


@dataclass
class PreparedData:
    train: pd.DataFrame
    test: pd.DataFrame
    thresholds: IntensityThresholds
    cleaning_log: dict

    @property
    def X_train(self):
        return self.train[INPUT_COLUMNS]

    @property
    def X_test(self):
        return self.test[INPUT_COLUMNS]

    @property
    def y_train(self):
        return self.train[TARGET].to_numpy()

    @property
    def y_test(self):
        return self.test[TARGET].to_numpy()

    @property
    def y_train_cls(self):
        return to_intensity(self.y_train, self.thresholds)

    @property
    def y_test_cls(self):
        return to_intensity(self.y_test, self.thresholds)


def prepare_data(raw: pd.DataFrame | None = None, test_start=TEST_START) -> PreparedData:
    raw = load_raw() if raw is None else raw
    clean, log = clean_dataset(raw)
    train, test = chronological_split(clean, test_start)
    thresholds = derive_thresholds(train[TARGET])  # training period only
    return PreparedData(train, test, thresholds, log)


def _score(task, y_true, y_pred):
    return regression_metrics(y_true, y_pred) if task == "regression" else classification_metrics(y_true, y_pred)


def time_series_cv(model, X, y_volume, task, n_splits=CV_SPLITS) -> np.ndarray:
    """Expanding-window CV. For classification the class thresholds are re-derived from each
    fold's training part, so the validation fold never shapes its own labels."""
    key = "RMSE" if task == "regression" else "F1"
    scores = []
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(X):
        m = clone(model)
        if task == "regression":
            y_tr, y_va = y_volume[tr], y_volume[va]
        else:
            thr = derive_thresholds(y_volume[tr])
            y_tr, y_va = to_intensity(y_volume[tr], thr), to_intensity(y_volume[va], thr)
        m.fit(X.iloc[tr], y_tr)
        scores.append(_score(task, y_va, m.predict(X.iloc[va]))[key])
    return np.array(scores)


def compare_models(models: dict, data: PreparedData, task: str, n_splits=CV_SPLITS):
    """Return (comparison table, fitted models). Fitted models are trained on the full training period."""
    if task not in ("regression", "classification"):
        raise ValueError(task)
    y_tr = data.y_train if task == "regression" else data.y_train_cls
    y_te = data.y_test if task == "regression" else data.y_test_cls
    key = "RMSE" if task == "regression" else "F1"

    rows, fitted = [], {}
    for name, model in models.items():
        cv = time_series_cv(model, data.X_train, data.y_train, task, n_splits)
        m = clone(model).fit(data.X_train, y_tr)
        fitted[name] = m
        test_scores = _score(task, y_te, m.predict(data.X_test))
        train_key = _score(task, y_tr, m.predict(data.X_train))[key]
        rows.append({"Model": name, f"CV_{key}_mean": cv.mean(), f"CV_{key}_std": cv.std(),
                     f"Train_{key}": train_key, **test_scores})
    table = pd.DataFrame(rows).set_index("Model")
    return table, fitted


def select_best(table: pd.DataFrame, task: str) -> str:
    """Chosen on cross-validation (training period), never on the test year."""
    if task == "regression":
        return table["CV_RMSE_mean"].idxmin()
    return table["CV_F1_mean"].idxmax()


def save_bundle(path, regressor, classifier, data: PreparedData, selected: dict, extra: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "regressor": regressor,
        "classifier": classifier,
        "thresholds": data.thresholds.to_dict(),
        "input_columns": INPUT_COLUMNS,
        "selected_models": selected,
        "sklearn_version": sklearn.__version__,
        "train_period": [str(data.train.date_time.min()), str(data.train.date_time.max())],
        "test_period": [str(data.test.date_time.min()), str(data.test.date_time.max())],
        **(extra or {}),
    }
    joblib.dump(bundle, path, compress=3)  # ~59 MB uncompressed, mostly the random forest
    return bundle


def save_outputs(data, reg_table, reg_fitted, cls_table, cls_fitted,
                 model_path=MODEL_PATH, reports_dir=REPORTS_DIR) -> dict:
    """Select the best model per task, save the bundle and the comparison reports. Used by the CLI and the notebook."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    best_reg, best_cls = select_best(reg_table, "regression"), select_best(cls_table, "classification")
    reg_table.to_csv(reports_dir / "regression_comparison.csv")
    cls_table.to_csv(reports_dir / "classification_comparison.csv")
    selected = {"regression": best_reg, "classification": best_cls}
    save_bundle(model_path, reg_fitted[best_reg], cls_fitted[best_cls], data, selected)
    summary = {
        "selected_models": selected,
        "thresholds": data.thresholds.to_dict(),
        "cleaning_log": data.cleaning_log,
        "rows_train": len(data.train),
        "rows_test": len(data.test),
        "test_metrics": {
            "regression": reg_table.loc[best_reg, ["MAE", "MSE", "RMSE", "R2"]].to_dict(),
            "classification": cls_table.loc[best_cls, ["Accuracy", "Precision", "Recall", "F1", "Recall_High"]].to_dict(),
        },
    }
    (reports_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def train_and_save(model_path=MODEL_PATH, reports_dir=REPORTS_DIR) -> dict:
    data = prepare_data()
    reg_table, reg_fitted = compare_models(regression_models(), data, "regression")
    cls_table, cls_fitted = compare_models(classification_models(), data, "classification")
    summary = save_outputs(data, reg_table, reg_fitted, cls_table, cls_fitted, model_path, reports_dir)
    return {"summary": summary, "regression": reg_table, "classification": cls_table}


if __name__ == "__main__":
    out = train_and_save()
    pd.set_option("display.width", 160)
    print(out["regression"].round(3))
    print(out["classification"].round(3))
    print(json.dumps(out["summary"], indent=2, default=float))
