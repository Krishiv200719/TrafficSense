"""Load the saved model bundle and predict from raw records (same columns as the UCI CSV).

    python -m trafficsense.predict --example
    python -m trafficsense.predict --input new_hours.csv --output predictions.csv
"""
import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .features import INPUT_COLUMNS
from .intensity import INTENSITY_LABELS, IntensityThresholds, to_intensity

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "trafficsense.joblib"

EXAMPLE_RECORDS = [
    {"date_time": "2018-10-02 08:00:00", "holiday": None, "temp": 283.0, "rain_1h": 0.0,
     "snow_1h": 0.0, "clouds_all": 40, "weather_main": "Clouds"},
    {"date_time": "2018-10-07 03:00:00", "holiday": None, "temp": 279.0, "rain_1h": 0.0,
     "snow_1h": 0.0, "clouds_all": 1, "weather_main": "Clear"},
    {"date_time": "2018-12-25 17:00:00", "holiday": "Christmas Day", "temp": 265.0, "rain_1h": 0.0,
     "snow_1h": 0.2, "clouds_all": 90, "weather_main": "Snow"},
]


def load_bundle(path=DEFAULT_MODEL_PATH) -> dict:
    bundle = joblib.load(path)
    if bundle.get("sklearn_version") != sklearn.__version__:
        warnings.warn(f"model saved with scikit-learn {bundle.get('sklearn_version')}, "
                      f"running {sklearn.__version__}; predictions may differ")
    return bundle


def predict(records, bundle: dict) -> pd.DataFrame:
    df = pd.DataFrame(records)
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing input columns: {missing}")
    X = df[INPUT_COLUMNS]
    volume = np.clip(bundle["regressor"].predict(X), 0, None)
    clf = bundle["classifier"]
    out = df[["date_time"]].copy()
    out["predicted_volume"] = np.round(volume).astype(int)
    out["predicted_intensity"] = clf.predict(X)
    # Intensity implied by the predicted volume, using the same training thresholds;
    # shown next to the classifier's answer so disagreements are visible.
    out["intensity_from_volume"] = to_intensity(volume, IntensityThresholds(**bundle["thresholds"]))
    proba = dict(zip(clf.classes_, clf.predict_proba(X).T))
    for label in INTENSITY_LABELS:
        out[f"p_{label}"] = proba[label].round(3)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL_PATH)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="CSV with columns: " + ", ".join(INPUT_COLUMNS))
    src.add_argument("--example", action="store_true", help="predict three built-in example hours")
    ap.add_argument("--output", help="write predictions to this CSV instead of printing")
    args = ap.parse_args(argv)

    if not Path(args.model).is_file():
        ap.error(f"model file not found: {args.model} (train one with: python -m trafficsense.training)")
    bundle = load_bundle(args.model)
    records = EXAMPLE_RECORDS if args.example else pd.read_csv(args.input)
    result = predict(records, bundle)
    if args.output:
        result.to_csv(args.output, index=False)
    else:
        print(result.to_string(index=False))


if __name__ == "__main__":
    main()
