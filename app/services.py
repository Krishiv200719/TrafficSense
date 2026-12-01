"""Data and prediction services for the Streamlit frontend (no Streamlit imports here).

Everything goes through the existing ``trafficsense`` package:
  * the dataset is cleaned with ``trafficsense.data.clean_dataset`` (the training cleaning),
  * analysis columns come from ``trafficsense.features.build_features`` (the pipeline's own
    feature step), so "weekend", "holiday" and "hour" mean exactly what the model sees,
  * predictions call ``trafficsense.predict.predict`` on raw-schema rows built by
    ``trafficsense.app.make_record``; preprocessing happens only inside the saved pipelines,
  * model comparison numbers are read from ``reports/`` (written by training) and the
    selected model is recomputed with ``trafficsense.training.select_best``.
Nothing is trained here.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from trafficsense.app import HOLIDAYS, NO_HOLIDAY, make_record, weather_options
from trafficsense.data import PROJECT_ROOT, RAW_DATA_PATH, TARGET, TEST_START, clean_dataset, load_raw
from trafficsense.evaluation import classification_metrics, confusion_frame, regression_metrics
from trafficsense.features import INPUT_COLUMNS, MAX_PLAUSIBLE_RAIN_MM, build_features
from trafficsense.intensity import INTENSITY_LABELS, IntensityThresholds, to_intensity
from trafficsense.predict import DEFAULT_MODEL_PATH, load_bundle, predict
from trafficsense.training import select_best

REPORTS_DIR = PROJECT_ROOT / "reports"
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Input limits for the prediction form. They bracket what the training data contains
# (temperature -29.8 to 36.9 °C, snow up to 0.51 mm/h, rain capped at the pipeline's 100 mm/h).
TEMP_RANGE_C = (-40.0, 45.0)
RAIN_RANGE_MM = (0.0, MAX_PLAUSIBLE_RAIN_MM)
SNOW_RANGE_MM = (0.0, 10.0)
CLOUDS_RANGE = (0, 100)
PRECIPITATION_WEATHER = {"Rain", "Drizzle", "Thunderstorm", "Squall"}


class ModelUnavailable(RuntimeError):
    """The saved model bundle is missing or unreadable."""


# ---------------------------------------------------------------------- loading

def load_model(path: Path | str = DEFAULT_MODEL_PATH) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ModelUnavailable(f"Model file not found at {path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path}. "
                               "Train it with: python -m trafficsense.training")
    try:
        return load_bundle(path)
    except Exception as err:  # unreadable / incompatible pickle
        raise ModelUnavailable(f"The model file could not be loaded ({type(err).__name__}: {err}).") from err


def load_summary(reports_dir: Path = REPORTS_DIR) -> dict:
    return json.loads((Path(reports_dir) / "summary.json").read_text())


@dataclass
class Dataset:
    """The cleaned dataset (one row per hour) with analysis columns added."""
    frame: pd.DataFrame
    cleaning_log: dict
    thresholds: IntensityThresholds
    raw_rows: int
    inputs: pd.DataFrame           # the same hours in the raw model-input schema (what training fed the pipelines)

    @property
    def train(self) -> pd.DataFrame:
        return self.frame[self.frame["split"] == "Train"]

    @property
    def test(self) -> pd.DataFrame:
        return self.frame[self.frame["split"] == "Test"]


def load_dataset(thresholds: dict, path: Path = RAW_DATA_PATH) -> Dataset:
    """Clean the raw CSV exactly as training does and add descriptive columns.

    ``thresholds`` are the training-period tertiles stored with the model / in summary.json;
    they are not re-derived here."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Dataset not found at {path}. Download it from UCI (dataset 492).")
    raw = load_raw(path)
    clean, log = clean_dataset(raw)
    feats = build_features(clean[INPUT_COLUMNS])
    thr = IntensityThresholds(**thresholds)
    df = pd.DataFrame({
        "date_time": clean["date_time"],
        "traffic_volume": clean[TARGET].astype(int),
        "weather_main": clean["weather_main"],
        "holiday": clean["holiday"],
        "temp_c": feats["temp_c"],
        "rain_1h": feats["rain_1h"],
        "snow_1h": feats["snow_1h"],
        "clouds_all": feats["clouds_all"],
        "hour": feats["hour"],
        "day_of_week": feats["day_of_week"],
        "month": feats["month"],
        "is_weekend": feats["is_weekend"].astype(bool),
        "is_holiday": feats["is_holiday"].astype(bool),
    })
    df["year"] = df["date_time"].dt.year
    df["day_name"] = pd.Categorical(df["day_of_week"].map(dict(enumerate(DAY_NAMES))), DAY_NAMES, ordered=True)
    df["day_type"] = np.where(df["is_weekend"], "Weekend", "Weekday")
    df["intensity"] = pd.Categorical(to_intensity(df["traffic_volume"], thr), INTENSITY_LABELS, ordered=True)
    df["split"] = np.where(df["date_time"] < TEST_START, "Train", "Test")
    return Dataset(df.reset_index(drop=True), log, thr, len(raw), clean[INPUT_COLUMNS].reset_index(drop=True))


# ---------------------------------------------------------------- model results

@dataclass
class ModelResults:
    regression: pd.DataFrame       # index = model name; CV_* (training period) and test-year columns
    classification: pd.DataFrame
    selected: dict                 # {"regression": name, "classification": name}
    summary: dict


def load_results(reports_dir: Path = REPORTS_DIR) -> ModelResults:
    reports_dir = Path(reports_dir)
    reg = pd.read_csv(reports_dir / "regression_comparison.csv", index_col="Model")
    cls = pd.read_csv(reports_dir / "classification_comparison.csv", index_col="Model")
    selected = {"regression": select_best(reg, "regression"),
                "classification": select_best(cls, "classification")}
    return ModelResults(reg, cls, selected, load_summary(reports_dir))


@dataclass
class TestEvaluation:
    """The saved models re-scored on the test year (Oct 2017 - Sep 2018)."""
    frame: pd.DataFrame            # date_time, actual volume/class, predicted volume/class
    regression: dict
    classification: dict
    confusion: pd.DataFrame


def evaluate_on_test(bundle: dict, dataset: Dataset) -> TestEvaluation:
    is_test = (dataset.frame["split"] == "Test").to_numpy()
    X = dataset.inputs[is_test]
    test = dataset.frame[is_test]
    # Scored on the raw pipeline outputs, as the training report is.
    frame = pd.DataFrame({"date_time": test["date_time"].to_numpy(), "actual": test["traffic_volume"].to_numpy(),
                          "predicted": bundle["regressor"].predict(X),
                          "actual_class": test["intensity"].astype(str).to_numpy(),
                          "predicted_class": bundle["classifier"].predict(X)})
    return TestEvaluation(frame, regression_metrics(frame["actual"], frame["predicted"]),
                          classification_metrics(frame["actual_class"], frame["predicted_class"]),
                          confusion_frame(frame["actual_class"], frame["predicted_class"]))


# ------------------------------------------------------------------- prediction

@dataclass
class PredictionRequest:
    date: dt.date | None
    hour: int
    temp_c: float
    weather: str
    rain_mm: float
    snow_mm: float
    clouds_pct: int
    holiday: str = NO_HOLIDAY


@dataclass
class Validation:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _in(value, lo, hi) -> bool:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return np.isfinite(v) and lo <= v <= hi


def validate(req: PredictionRequest, bundle: dict, dataset: Dataset | None = None) -> Validation:
    """Hard errors block the prediction; warnings flag unusual but valid combinations."""
    v = Validation()
    if req.date is None:
        v.errors.append("Choose a date.")
    if not isinstance(req.hour, (int, np.integer)) or not 0 <= req.hour <= 23:
        v.errors.append("Time must be a whole hour between 00:00 and 23:00.")
    checks = [("Temperature", req.temp_c, TEMP_RANGE_C, "°C"), ("Rainfall", req.rain_mm, RAIN_RANGE_MM, "mm/h"),
              ("Snowfall", req.snow_mm, SNOW_RANGE_MM, "mm/h"), ("Cloud cover", req.clouds_pct, CLOUDS_RANGE, "%")]
    for name, value, (lo, hi), unit in checks:
        if not _in(value, lo, hi):
            v.errors.append(f"{name} must be a number between {lo:g} and {hi:g} {unit}.")
    options = weather_options(bundle)
    if req.weather not in options:
        v.errors.append(f"Weather must be one of the conditions the model was trained on: {', '.join(options)}.")
    if req.holiday not in [NO_HOLIDAY, *HOLIDAYS]:
        v.errors.append("Holiday must be 'No holiday' or one of the listed holidays.")
    if not v.ok:
        return v

    if req.rain_mm > 0 and req.weather in ("Clear", "Clouds"):
        v.warnings.append(f"Rainfall is {req.rain_mm:g} mm/h but the weather is '{req.weather}'.")
    if req.weather in PRECIPITATION_WEATHER and req.rain_mm == 0:
        v.warnings.append(f"The weather is '{req.weather}' but rainfall is 0 mm/h.")
    if req.snow_mm > 0 and req.temp_c > 5:
        v.warnings.append(f"Snowfall at {req.temp_c:g} °C is unusual.")
    if req.snow_mm > 0.51:
        v.warnings.append("The training data never records more than 0.51 mm/h of snow; the model is extrapolating.")
    if dataset is not None and req.holiday != NO_HOLIDAY and req.date is not None:
        months = holiday_months(dataset).get(req.holiday, set())
        if months and req.date.month not in months:
            v.warnings.append(f"{req.holiday} does not fall in {req.date:%B} in the dataset.")
    return v


def holiday_months(dataset: Dataset) -> dict[str, set[int]]:
    h = dataset.frame.dropna(subset=["holiday"])
    return {name: set(g["month"]) for name, g in h.groupby("holiday")}


def to_record(req: PredictionRequest) -> dict:
    """The request as one row in the raw dataset schema (Kelvin, holiday name or None)."""
    return make_record(req.date, req.hour, req.temp_c, req.weather, req.rain_mm, req.snow_mm,
                       req.clouds_pct, req.holiday)


def predict_request(req: PredictionRequest, bundle: dict) -> pd.Series:
    return predict([to_record(req)], bundle).iloc[0]


def predict_day(req: PredictionRequest, bundle: dict) -> pd.DataFrame:
    """The same date and conditions for all 24 hours, through the same saved pipelines."""
    base = to_record(req)
    records = [{**base, "date_time": f"{req.date:%Y-%m-%d} {h:02d}:00:00"} for h in range(24)]
    out = predict(records, bundle)
    out["hour"] = range(24)
    return out


def predict_week(req: PredictionRequest, bundle: dict, days: int = 7) -> pd.DataFrame:
    """Every hour from the chosen date for ``days`` days, conditions held at the chosen weather.

    The holiday applies only to the chosen date; the other days are predicted as ordinary days."""
    base = to_record(req)
    start = pd.Timestamp(req.date)
    stamps = pd.date_range(start, periods=24 * days, freq="h")
    records = [{**base, "date_time": f"{t:%Y-%m-%d %H:00:00}",
                "holiday": base["holiday"] if t.normalize() == start else None} for t in stamps]
    out = predict(records, bundle)
    out["date_time"] = stamps
    return out


def historical_hour_profile(dataset: Dataset, weekend: bool, holiday: bool) -> pd.DataFrame:
    """Observed volume by hour for the same kind of day (training period only)."""
    tr = dataset.train
    same = tr[(tr["is_weekend"] == weekend) & (tr["is_holiday"] == holiday)]
    if len(same) < 24 * 5:  # e.g. holidays that fall on weekends are rare
        same = tr[tr["is_weekend"] == weekend]
    g = same.groupby("hour")["traffic_volume"]
    return pd.DataFrame({"median": g.median(), "q25": g.quantile(0.25), "q75": g.quantile(0.75),
                         "n_days": g.size()}).reset_index()


# ----------------------------------------------------------------- aggregations

def intensity_counts(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby(["split", "intensity"], observed=False).size().rename("hours").reset_index()
    out["share"] = out["hours"] / out.groupby("split")["hours"].transform("sum")
    return out


def hourly_profile(df: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    keys = ["hour"] if by is None else [by, "hour"]
    g = df.groupby(keys, observed=True)["traffic_volume"]
    return pd.DataFrame({"mean": g.mean(), "median": g.median(), "q25": g.quantile(0.25),
                         "q75": g.quantile(0.75), "hours": g.size()}).reset_index()


def day_type_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("day_type")
    return pd.DataFrame({
        "mean_volume": g["traffic_volume"].mean(),
        "median_volume": g["traffic_volume"].median(),
        "peak_hour_mean": df.groupby(["day_type", "hour"])["traffic_volume"].mean().groupby(level=0).max(),
        "share_high": g["intensity"].apply(lambda s: (s == "High").mean()),
        "hours": g.size(),
    }).reindex(["Weekday", "Weekend"]).reset_index()


def monthly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Mean hourly volume per calendar month; months with under 200 recorded hours are dropped
    (the source has a 10-month gap from Aug 2014 to Jun 2015); they stay as NaN rows."""
    m = df.set_index("date_time")["traffic_volume"].resample("MS").agg(["mean", "size"])
    m.loc[m["size"] < 200, "mean"] = np.nan  # kept as gaps so a line chart breaks instead of bridging them
    return m.rename(columns={"mean": "mean_volume", "size": "hours"}).reset_index()


def weather_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("weather_main")["traffic_volume"]
    return pd.DataFrame({"hours": g.size(), "median": g.median(), "mean": g.mean()}).sort_values(
        "hours", ascending=False).reset_index()


def temperature_bins(df: pd.DataFrame, width: float = 2.5) -> pd.DataFrame:
    d = df.dropna(subset=["temp_c"])
    edges = np.arange(np.floor(d["temp_c"].min() / width) * width, d["temp_c"].max() + width, width)
    b = pd.cut(d["temp_c"], edges, include_lowest=True)
    g = d.groupby(b, observed=True)["traffic_volume"]
    out = pd.DataFrame({"mean": g.mean(), "q25": g.quantile(0.25), "q75": g.quantile(0.75), "hours": g.size()})
    out["temp_mid"] = [iv.mid for iv in out.index]
    return out[out["hours"] >= 30].reset_index(drop=True)


# ------------------------------------------------- EDA required by the project brief

CORR_COLUMNS = {"traffic_volume": "Volume", "hour": "Hour", "temp_c": "Temp °C", "rain_1h": "Rain", "snow_1h": "Snow",
                "clouds_all": "Clouds", "is_holiday": "Holiday", "is_weekend": "Weekend", "is_workday": "Workday"}
PAIR_COLUMNS = {"traffic_volume": "Volume", "hour": "Hour", "temp_c": "Temp °C", "clouds_all": "Clouds"}


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of the numeric features and the target (same columns as the notebook)."""
    d = df.assign(is_workday=~df["is_weekend"] & ~df["is_holiday"])[list(CORR_COLUMNS)].astype(float)
    return d.corr().rename(index=CORR_COLUMNS, columns=CORR_COLUMNS)


def pair_rows(df: pd.DataFrame, limit: int = 6000) -> tuple[pd.DataFrame, int]:
    """Real hours for the pair plot. Above `limit` rows every k-th hour (in time order) is kept so the
    browser stays responsive; k is returned so the page can say so. No values are synthesised."""
    step = max(1, int(np.ceil(len(df) / limit)))
    return df.iloc[::step], step


def weather_intensity_counts(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby(["weather_main", "intensity"], observed=False).size().rename("hours").reset_index()
    order = df["weather_main"].value_counts().index
    out["weather_main"] = pd.Categorical(out["weather_main"], list(order), ordered=True)
    return out.sort_values(["weather_main", "intensity"])


def permutation_importance_test(bundle: dict, dataset: Dataset) -> pd.Series:
    """Permutation importance of the saved regressor, computed exactly as in the notebook: 3,000 test-year
    hours (random_state=0), 5 repeats, increase in RMSE when one input column is shuffled."""
    from sklearn.inspection import permutation_importance
    is_test = (dataset.frame["split"] == "Test").to_numpy()
    X = dataset.inputs[is_test].reset_index(drop=True)
    y = dataset.frame.loc[is_test, "traffic_volume"].to_numpy()
    idx = X.sample(3000, random_state=0).index
    pi = permutation_importance(bundle["regressor"], X.loc[idx], y[idx], scoring="neg_root_mean_squared_error",
                                n_repeats=5, random_state=0, n_jobs=1)
    return pd.Series(pi.importances_mean, index=INPUT_COLUMNS).sort_values()


# One-sentence, data-derived insights shown under each chart (the brief asks for the insight, not only the graph).

def insight_hour(df: pd.DataFrame) -> str:
    p = hourly_profile(df).set_index("hour")["mean"]
    am, pm = p.loc[5:11].idxmax(), p.loc[12:20].idxmax()
    return (f"Volume is lowest at {p.idxmin():02d}:00 ({p.min():,.0f} veh/h) and peaks at {am:02d}:00 "
            f"({p[am]:,.0f}) and {pm:02d}:00 ({p[pm]:,.0f}): a two-peak commuter pattern, so hour is the strongest "
            "single input.")


def insight_dow(df: pd.DataFrame) -> str:
    m = df.groupby("day_name", observed=True)["traffic_volume"].mean()
    wk = m.drop(["Saturday", "Sunday"], errors="ignore").mean()
    sun = m.get("Sunday", np.nan)
    if np.isnan(sun):
        return f"Weekday hours average {wk:,.0f} vehicles."
    return (f"Weekdays average {wk:,.0f} vehicles per hour and rise towards Friday; Sunday averages {sun:,.0f}, "
            f"{1 - sun / wk:.0%} lower.")


def insight_month(series: pd.DataFrame, by_month: pd.DataFrame) -> str:
    b = by_month.set_index("label")["mean"]
    return (f"Month-to-month means stay within {b.min():,.0f}–{b.max():,.0f} veh/h ({b.idxmin()} lowest, "
            f"{b.idxmax()} highest): season matters far less than the hour of day.")


def insight_weather(ws: pd.DataFrame) -> str:
    common = ws[ws["hours"] >= 200].set_index("weather_main")["median"]
    return (f"Among conditions with at least 200 hours, medians range from {common.min():,.0f} ({common.idxmin()}) to "
            f"{common.max():,.0f} ({common.idxmax()}). The spread inside each box is far larger, because time of day "
            "dominates; weather shifts volume only modestly.")


def insight_temperature(df: pd.DataFrame) -> str:
    r = df[["temp_c", "traffic_volume"]].dropna().corr().iloc[0, 1]
    return (f"Correlation between temperature and volume is {r:+.2f}: a weak link. Warmer hours tend to be daytime "
            "hours, which explains much of it.")


def insight_intensity_hour(df: pd.DataFrame) -> str:
    s = df.assign(high=df["intensity"] == "High").groupby("hour")["high"].mean()
    busy = s[s >= 0.5].index
    span = f"{busy.min():02d}:00–{busy.max():02d}:00" if len(busy) else "no hour"
    night = s.loc[0:4].mean()
    tail = "no hour between 00:00 and 04:00 is High" if night == 0 else f"only {night:.0%} of 00:00–04:00 hours are High"
    return f"More than half of hours are High from {span}, while {tail}."


def insight_daytype(df: pd.DataFrame) -> str:
    p = hourly_profile(df, "day_type").set_index(["day_type", "hour"])["mean"]
    if not {"Weekday", "Weekend"} <= set(p.index.get_level_values(0)):
        return "Only one day type is in the current selection."
    wk, we = p.loc["Weekday"], p.loc["Weekend"]
    return (f"Weekdays have a sharp {wk.loc[5:10].idxmax():02d}:00 rush ({wk.loc[5:10].max():,.0f}); weekends have no "
            f"morning peak and a single broad midday high around {we.idxmax():02d}:00 ({we.max():,.0f}).")


def insight_correlation(corr: pd.DataFrame) -> str:
    v = corr["Volume"].drop("Volume")
    top = v.abs().sort_values(ascending=False)
    a, b = top.index[0], top.index[1]
    return (f"The strongest linear links to volume are {a} ({v[a]:+.2f}) and {b} ({v[b]:+.2f}); rain, snow and "
            "clouds are near zero. Hour matters through a non-linear daily curve, which is why tree models beat "
            "linear ones.")


def insight_counts(counts: pd.DataFrame) -> str:
    tot = counts.groupby("weather_main", observed=True)["hours"].sum().sort_values(ascending=False)
    share = tot.iloc[:2].sum() / tot.sum()
    return (f"{tot.index[0]} and {tot.index[1]} make up {share:.0%} of hours; Squall, Smoke and Fog are rare, so the "
            "model has little evidence for them.")


def insight_pair(df: pd.DataFrame) -> str:
    h = df.assign(high=df["intensity"] == "High")
    day = h.loc[h["hour"].between(6, 17), "high"].mean()
    night = h.loc[h["hour"] <= 5, "high"].mean()
    temp = h.dropna(subset=["temp_c"]).groupby(pd.qcut(h["temp_c"].dropna(), 5, duplicates="drop"),
                                                observed=True)["high"].mean()
    return (f"High hours are {day:.0%} of 06:00–17:00 but {night:.0%} of 00:00–05:00, while across temperature "
            f"fifths the High share only moves between {temp.min():.0%} and {temp.max():.0%}: the hour drives the "
            "class, temperature and cloud cover barely separate it.")
