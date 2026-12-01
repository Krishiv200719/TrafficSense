"""Row-level feature engineering shared by training and prediction.

``build_features`` runs inside every saved model pipeline (as its first step),
so the exact same transformation is applied to training data and to new raw
records. It only looks at one row at a time: no statistics are computed here,
which is what keeps it free of train/test leakage. Learned statistics (medians,
scaling) live in the sklearn steps after it and are fitted on training data only.
"""
import numpy as np
import pandas as pd

INPUT_COLUMNS = ["date_time", "holiday", "temp", "rain_1h", "snow_1h", "clouds_all", "weather_main"]

TIME_CATEGORICAL = ["hour", "day_of_week", "month"]
WEATHER_CATEGORICAL = ["weather_main"]
NUMERIC_FEATURES = ["temp_c", "rain_1h", "snow_1h", "clouds_all", "is_holiday", "is_weekend", "is_workday"]
FEATURE_COLUMNS = TIME_CATEGORICAL + WEATHER_CATEGORICAL + NUMERIC_FEATURES

KELVIN_OFFSET = 273.15
# Highest hourly rainfall ever recorded in Minnesota is far below this; the one
# 9,831 mm/h reading in the data is a sensor error.
MAX_PLAUSIBLE_RAIN_MM = 100.0


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw-schema rows (as in the UCI CSV) into model features."""
    missing = [c for c in INPUT_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"missing input columns: {missing}")

    ts = pd.to_datetime(raw["date_time"], errors="coerce")
    if ts.isna().any():
        raise ValueError("every row needs a valid date_time")

    temp_k = pd.to_numeric(raw["temp"], errors="coerce")
    temp_k = temp_k.where(temp_k > 0)  # 0 K is physically impossible -> missing
    rain = pd.to_numeric(raw["rain_1h"], errors="coerce")
    rain = rain.where((rain >= 0) & (rain <= MAX_PLAUSIBLE_RAIN_MM))
    snow = pd.to_numeric(raw["snow_1h"], errors="coerce")
    snow = snow.where(snow >= 0)
    clouds = pd.to_numeric(raw["clouds_all"], errors="coerce")
    clouds = clouds.where((clouds >= 0) & (clouds <= 100))

    holiday = raw["holiday"]
    is_holiday = holiday.notna() & ~holiday.astype(str).str.strip().isin(["", "None", "nan"])
    is_weekend = ts.dt.day_of_week >= 5

    weather = raw["weather_main"].astype(object)
    weather = weather.where(weather.notna(), np.nan)

    return pd.DataFrame(
        {
            "hour": ts.dt.hour.to_numpy(),
            "day_of_week": ts.dt.day_of_week.to_numpy(),
            "month": ts.dt.month.to_numpy(),
            "weather_main": weather.to_numpy(),
            "temp_c": (temp_k - KELVIN_OFFSET).to_numpy(),
            "rain_1h": rain.to_numpy(),
            "snow_1h": snow.to_numpy(),
            "clouds_all": clouds.to_numpy(dtype=float),
            "is_holiday": is_holiday.astype(int).to_numpy(),
            "is_weekend": is_weekend.astype(int).to_numpy(),
            "is_workday": (~is_weekend & ~is_holiday).astype(int).to_numpy(),
        },
        index=raw.index,
    )[FEATURE_COLUMNS]
