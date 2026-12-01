import pandas as pd
import pytest

from trafficsense.data import TEST_START, chronological_split, clean_dataset


def test_clean_removes_duplicates_and_sorts(raw_small):
    dup_exact = raw_small.iloc[[5]]
    dup_ts = raw_small.iloc[[10]].assign(weather_main="Mist")  # same hour, other weather
    shuffled = pd.concat([raw_small, dup_exact, dup_ts]).sample(frac=1, random_state=1)
    clean, log = clean_dataset(shuffled)
    assert len(clean) == len(raw_small)
    assert clean["date_time"].is_unique
    assert clean["date_time"].is_monotonic_increasing
    assert log["exact_duplicates_removed"] == 1
    assert log["duplicate_timestamps_removed"] == 1


def test_holiday_label_spread_to_whole_day(raw_small):
    raw = raw_small.copy()
    raw.loc[raw["date_time"] == "2016-01-01 00:00:00", "holiday"] = "New Years Day"
    clean, _ = clean_dataset(raw)
    day = clean["date_time"].dt.normalize() == pd.Timestamp("2016-01-01")
    assert (clean.loc[day, "holiday"] == "New Years Day").all()
    assert day.sum() == 24
    assert clean.loc[~day, "holiday"].isna().all()


def test_split_is_chronological_and_complete(raw_small):
    clean, _ = clean_dataset(raw_small)
    cut = "2016-02-15"
    train, test = chronological_split(clean, cut)
    assert train["date_time"].max() < pd.Timestamp(cut) <= test["date_time"].min()
    assert len(train) + len(test) == len(clean)
    assert set(train["date_time"]).isdisjoint(test["date_time"])
    # order inside each part is preserved (no shuffling)
    assert train["date_time"].is_monotonic_increasing and test["date_time"].is_monotonic_increasing


def test_split_rejects_unsorted_and_empty(raw_small):
    clean, _ = clean_dataset(raw_small)
    with pytest.raises(ValueError):
        chronological_split(clean.iloc[::-1], "2016-02-15")
    with pytest.raises(ValueError):
        chronological_split(clean, "2030-01-01")


def test_real_data_cleaning_and_split(real_raw):
    clean, log = clean_dataset(real_raw)
    assert log["rows_raw"] == 48204
    assert clean["date_time"].is_unique
    # traffic volume never differs between duplicate-hour rows, so dropping them loses nothing
    assert (real_raw.groupby("date_time")["traffic_volume"].nunique() == 1).all()
    train, test = chronological_split(clean)
    assert train["date_time"].max() < TEST_START <= test["date_time"].min()
    assert 0.15 < len(test) / len(clean) < 0.30


def test_conflicting_volumes_in_one_hour_are_refused(raw_small):
    conflict = raw_small.iloc[[10]].assign(traffic_volume=raw_small.iloc[10]["traffic_volume"] + 1)
    with pytest.raises(ValueError, match="conflicting traffic_volume"):
        clean_dataset(pd.concat([raw_small, conflict]))


def test_duplicate_strategies(raw_small):
    from trafficsense.data import WEATHER_PRIORITY
    hour = raw_small.iloc[[10]]
    raw = pd.concat([raw_small, hour.assign(weather_main="Mist"), hour.assign(weather_main="Snow")])
    raw.iloc[10, raw.columns.get_loc("weather_main")] = "Clouds"  # file order: Clouds, Mist, Snow
    first, _ = clean_dataset(raw)
    prio, _ = clean_dataset(raw, duplicate_strategy="priority")
    ts = pd.Timestamp(hour["date_time"].iloc[0])
    assert first.loc[first.date_time == ts, "weather_main"].item() == "Clouds"
    assert prio.loc[prio.date_time == ts, "weather_main"].item() == "Snow"
    assert WEATHER_PRIORITY.index("Snow") < WEATHER_PRIORITY.index("Mist") < WEATHER_PRIORITY.index("Clouds")
    assert len(first) == len(prio) == len(raw_small)
    with pytest.raises(ValueError, match="duplicate_strategy"):
        clean_dataset(raw, duplicate_strategy="mean")


def test_duplicate_report_on_real_data(real_raw):
    from trafficsense.data import duplicate_timestamp_report
    r = duplicate_timestamp_report(real_raw)
    assert r["timestamps"] == 40575
    assert r["timestamps_with_multiple_records"] == 5430
    assert r["extra_records"] == 7612
    assert r["groups_where_traffic_volume_differs"] == 0
    assert r["groups_where_weather_main_differs"] == 5349


def test_default_strategy_is_unchanged_first_record(real_raw):
    """Guards the shipped results: the default must still keep the first-listed record of each hour."""
    clean, log = clean_dataset(real_raw)
    expected = (real_raw.drop_duplicates().assign(date_time=lambda d: pd.to_datetime(d.date_time))
                .sort_values("date_time", kind="stable").drop_duplicates("date_time"))
    assert log["duplicate_timestamps_removed"] == 7612
    assert (clean["weather_main"].to_numpy() == expected["weather_main"].to_numpy()).all()
