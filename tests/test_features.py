import numpy as np
import pandas as pd
import pytest

from trafficsense.features import FEATURE_COLUMNS, INPUT_COLUMNS, build_features


def row(**kw):
    base = {"date_time": "2018-06-04 08:00:00", "holiday": None, "temp": 293.15, "rain_1h": 0.0,
            "snow_1h": 0.0, "clouds_all": 20, "weather_main": "Clear"}
    base.update(kw)
    return pd.DataFrame([base])


def test_basic_values():
    f = build_features(row()).iloc[0]
    assert list(build_features(row()).columns) == FEATURE_COLUMNS
    assert f["hour"] == 8 and f["day_of_week"] == 0 and f["month"] == 6
    assert f["temp_c"] == pytest.approx(20.0)
    assert f["is_weekend"] == 0 and f["is_holiday"] == 0 and f["is_workday"] == 1


@pytest.mark.parametrize("hol", [None, np.nan, "None", ""])
def test_no_holiday_spellings(hol):
    assert build_features(row(holiday=hol)).iloc[0]["is_holiday"] == 0


def test_holiday_and_weekend_flags():
    f = build_features(row(holiday="Memorial Day")).iloc[0]
    assert f["is_holiday"] == 1 and f["is_workday"] == 0
    f = build_features(row(date_time="2018-06-09 08:00:00")).iloc[0]  # Saturday
    assert f["is_weekend"] == 1 and f["is_workday"] == 0


def test_impossible_readings_become_missing():
    f = build_features(row(temp=0.0, rain_1h=9831.3, clouds_all=150, snow_1h=-1)).iloc[0]
    assert np.isnan(f["temp_c"]) and np.isnan(f["rain_1h"])
    assert np.isnan(f["clouds_all"]) and np.isnan(f["snow_1h"])


def test_row_wise_batch_equals_single(raw_small):
    """Prediction consistency: a row's features never depend on the other rows in the batch."""
    batch = build_features(raw_small[INPUT_COLUMNS])
    for i in [0, 17, 500, len(raw_small) - 1]:
        single = build_features(raw_small[INPUT_COLUMNS].iloc[[i]])
        pd.testing.assert_frame_equal(single, batch.iloc[[i]])


def test_missing_columns_and_bad_dates_rejected():
    with pytest.raises(ValueError, match="missing input columns"):
        build_features(row().drop(columns="temp"))
    with pytest.raises(ValueError, match="date_time"):
        build_features(row(date_time="not a date"))
