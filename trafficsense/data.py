"""Loading, dataset-level cleaning and the chronological train/test split.

Only steps that need the whole dataset live here (de-duplication, sorting,
spreading holiday labels across the day). Row-level corrections that must also
apply to new data at prediction time live in ``features.build_features``.
"""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv.gz"
TARGET = "traffic_volume"

# Everything from this timestamp on is the test set: one full year
# (Oct 2017 - Sep 2018) so every season is represented in the evaluation.
TEST_START = pd.Timestamp("2017-10-01")

# Most to least disruptive for driving; fixed from road-safety reasoning, not fitted to data.
WEATHER_PRIORITY = ["Thunderstorm", "Squall", "Snow", "Rain", "Drizzle", "Fog", "Smoke",
                    "Mist", "Haze", "Clouds", "Clear"]


def load_raw(path=RAW_DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def _is_holiday_label(s: pd.Series) -> pd.Series:
    return s.notna() & ~s.astype(str).str.strip().isin(["", "None", "nan"])


def duplicate_timestamp_report(raw: pd.DataFrame) -> dict:
    """Describe hours that appear more than once (after removing exact duplicate rows)."""
    df = raw.drop_duplicates()
    sizes = df.groupby("date_time").size()
    multi = df[df["date_time"].isin(sizes[sizes > 1].index)].groupby("date_time")
    differs = lambda col: int((multi[col].nunique(dropna=False) > 1).sum())
    return {
        "timestamps": len(sizes),
        "timestamps_with_multiple_records": int((sizes > 1).sum()),
        "extra_records": int((sizes - 1).sum()),
        "largest_group": int(sizes.max()),
        "groups_where_traffic_volume_differs": differs(TARGET),
        "groups_where_weather_main_differs": differs("weather_main"),
        "groups_where_temp_differs": differs("temp"),
        "groups_where_rain_1h_differs": differs("rain_1h"),
        "groups_where_clouds_all_differs": differs("clouds_all"),
    }


def clean_dataset(raw: pd.DataFrame, duplicate_strategy: str = "first") -> tuple[pd.DataFrame, dict]:
    """Return a cleaned copy (still in the raw column schema) and a log of what changed.

    duplicate_strategy: "first" (used for the shipped model) keeps the first-listed record of a
    repeated hour; "priority" keeps the record with the most road-relevant weather_main
    (WEATHER_PRIORITY) and exists for the sensitivity analysis in the notebook."""
    df = raw.copy()
    log = {"rows_raw": len(df)}

    df["date_time"] = pd.to_datetime(df["date_time"])
    if df["date_time"].isna().any():
        raise ValueError("unparseable date_time values in raw data")

    n = len(df)
    df = df.drop_duplicates()
    log["exact_duplicates_removed"] = n - len(df)

    # The source repeats an hour once per co-occurring weather condition (e.g. "Rain"
    # and "Mist" in the same hour). See duplicate_timestamp_report() for the numbers.
    # Strategy: one row per hour, keeping the first-listed record.
    #  * traffic_volume is identical within every repeated hour (checked below), so no
    #    target information is lost, while keeping all rows would count the same target
    #    several times.
    #  * The first-listed condition is the API's primary condition and is usually the
    #    precipitation (e.g. Snow before Mist 570x vs 147x). An order-independent
    #    alternative (keep the most road-relevant condition, WEATHER_PRIORITY) changes the
    #    label of 5.4 % of hours but moves time-series CV by far less than fold-to-fold
    #    noise, so the original strategy and its results are kept (notebook, "Duplicate
    #    timestamps").
    volume_varies = df.groupby("date_time")[TARGET].nunique() > 1
    if volume_varies.any():
        raise ValueError(f"{volume_varies.sum()} timestamps have conflicting traffic_volume; "
                         "keeping one record per hour would discard target information")
    if duplicate_strategy == "priority":
        rank = df["weather_main"].map({w: i for i, w in enumerate(WEATHER_PRIORITY)}).fillna(len(WEATHER_PRIORITY))
        df = df.assign(_rank=rank).sort_values(["date_time", "_rank"], kind="stable").drop(columns="_rank")
    elif duplicate_strategy == "first":
        df = df.sort_values("date_time", kind="stable")
    else:
        raise ValueError(f"unknown duplicate_strategy: {duplicate_strategy!r}")
    n = len(df)
    df = df.drop_duplicates("date_time", keep="first")
    log["duplicate_timestamps_removed"] = n - len(df)

    # Holidays are only labelled on the 00:00 row of the day. Spread the label to
    # every hour of that calendar date so the model sees the holiday effect at
    # rush hour too.
    flagged = df.loc[_is_holiday_label(df["holiday"]), ["date_time", "holiday"]]
    day_to_holiday = dict(zip(flagged["date_time"].dt.normalize(), flagged["holiday"]))
    log["holiday_rows_raw"] = len(flagged)
    df["holiday"] = df["date_time"].dt.normalize().map(day_to_holiday)
    log["holiday_rows_after_spreading"] = int(df["holiday"].notna().sum())

    # Count (not fix) impossible readings; build_features turns them into NaN
    # so that the same rule applies at prediction time.
    log["temp_zero_kelvin"] = int((df["temp"] <= 0).sum())
    log["rain_over_100mm"] = int((df["rain_1h"] > 100).sum())

    df = df.reset_index(drop=True)
    log["rows_clean"] = len(df)
    return df, log


def chronological_split(df: pd.DataFrame, test_start=TEST_START) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time: everything before ``test_start`` trains, the rest tests. No shuffling."""
    if not df["date_time"].is_monotonic_increasing:
        raise ValueError("data must be sorted by date_time before splitting")
    test_start = pd.Timestamp(test_start)
    train = df[df["date_time"] < test_start].reset_index(drop=True)
    test = df[df["date_time"] >= test_start].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError(f"split at {test_start} leaves an empty train or test set")
    return train, test
