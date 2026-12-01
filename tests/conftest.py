import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trafficsense.data import RAW_DATA_PATH  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: executes the full notebook (minutes)")


def make_raw(n_hours=24 * 60, start="2016-01-01", seed=0) -> pd.DataFrame:
    """Synthetic data in the exact UCI raw schema, with a daily rush-hour shape."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=n_hours, freq="h")
    hour = ts.hour.to_numpy()
    weekday = ts.day_of_week.to_numpy() < 5
    base = 500 + 2500 * np.exp(-((hour - 8) ** 2) / 6) + 2800 * np.exp(-((hour - 17) ** 2) / 6)
    volume = base * np.where(weekday, 1.0, 0.6) + rng.normal(0, 150, n_hours)
    weather = rng.choice(["Clear", "Clouds", "Rain", "Snow"], n_hours)
    return pd.DataFrame(
        {
            "holiday": [None] * n_hours,
            "temp": rng.normal(280, 10, n_hours),
            "rain_1h": np.where(weather == "Rain", rng.uniform(0, 5, n_hours), 0.0),
            "snow_1h": 0.0,
            "clouds_all": rng.integers(0, 101, n_hours),
            "weather_main": weather,
            "weather_description": weather,
            "date_time": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "traffic_volume": np.clip(volume, 0, None).round().astype(int),
        }
    )


@pytest.fixture
def raw_small():
    return make_raw()


@pytest.fixture(scope="session")
def real_raw():
    if not RAW_DATA_PATH.exists():
        pytest.skip("real dataset not downloaded")
    return pd.read_csv(RAW_DATA_PATH)
