"""The ipywidgets prediction form (runs headless: no browser or frontend needed)."""
import datetime as dt
import re

import numpy as np
import pytest

pytest.importorskip("ipywidgets")

from trafficsense.app import HOLIDAYS, NO_HOLIDAY, build_app, make_record, render_result_html, weather_options  # noqa: E402
from trafficsense.features import KELVIN_OFFSET  # noqa: E402
from trafficsense.predict import DEFAULT_MODEL_PATH, load_bundle, predict  # noqa: E402


@pytest.fixture(scope="module")
def bundle():
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("run `python -m trafficsense.training` first")
    return load_bundle()


def test_make_record_produces_raw_schema():
    rec = make_record(dt.date(2018, 10, 2), 8, 10.0, "Clouds", 0.5, 0.0, 40, NO_HOLIDAY)
    assert rec == {"date_time": "2018-10-02 08:00:00", "holiday": None, "temp": round(10.0 + KELVIN_OFFSET, 2),
                   "rain_1h": 0.5, "snow_1h": 0.0, "clouds_all": 40, "weather_main": "Clouds"}
    assert make_record(dt.date(2018, 12, 25), 0, 0, "Snow", 0, 0, 0, "Christmas Day")["holiday"] == "Christmas Day"


def test_make_record_rejects_bad_input():
    with pytest.raises(ValueError, match="date"):
        make_record(None, 8, 10, "Clear", 0, 0, 0, NO_HOLIDAY)
    with pytest.raises(ValueError, match="hour"):
        make_record(dt.date(2018, 1, 1), 24, 10, "Clear", 0, 0, 0, NO_HOLIDAY)


def test_weather_options_come_from_the_model(bundle):
    opts = weather_options(bundle)
    assert len(opts) == 11 and "Clouds" in opts and "Snow" in opts and "missing" not in opts


def test_app_uses_the_shared_prediction_pipeline(bundle):
    """The form must give exactly what predict() / the saved pipeline give for the same raw row."""
    app = build_app(bundle, run=False)
    app.date.value, app.hour.value = dt.date(2018, 10, 2), 8
    app.weather.value, app.temp.value, app.rain.value, app.snow.value, app.clouds.value = "Rain", 7.5, 1.2, 0.0, 90
    app.holiday.value = NO_HOLIDAY
    result = app.run()
    rec = app.record()
    expected = predict([rec], bundle).iloc[0]
    assert result["predicted_volume"] == expected["predicted_volume"]
    assert result["predicted_intensity"] == expected["predicted_intensity"]
    import pandas as pd
    direct = bundle["regressor"].predict(pd.DataFrame([rec]))[0]
    assert result["predicted_volume"] == round(max(direct, 0))


def test_card_shows_required_information(bundle):
    app = build_app(bundle, run=False)
    app.date.value, app.hour.value, app.holiday.value = dt.date(2018, 11, 22), 8, "Thanksgiving Day"
    result = app.run()
    card = app.output.value
    assert f"{int(result['predicted_volume']):,}" in card                    # volume
    assert f">{result['predicted_intensity']}</span>" in card                 # intensity badge
    assert bundle["selected_models"]["regression"] in card                    # selected models
    assert bundle["selected_models"]["classification"] in card
    for text in ["Thursday 22 November 2018", "08:00", "Thanksgiving Day", "Cloud cover"]:   # input summary
        assert text in card
    assert card.isascii()  # non-ASCII is emitted as character references


def test_button_click_updates_output(bundle):
    app = build_app(bundle, run=False)
    assert app.output.value == ""
    app.button.click()
    assert "Predicted traffic volume" in app.output.value


def test_invalid_date_shows_message_instead_of_crashing(bundle):
    app = build_app(bundle, run=False)
    app.date.value = None
    assert app.run() is None
    assert "please choose a date" in app.output.value


def test_every_option_gives_a_valid_prediction(bundle):
    app = build_app(bundle, run=False)
    app.date.value = dt.date(2019, 1, 7)
    for weather in weather_options(bundle):
        for holiday in [NO_HOLIDAY] + HOLIDAYS[:2]:
            app.weather.value, app.holiday.value = weather, holiday
            app.temp.value, app.rain.value, app.snow.value = app.temp.min, app.rain.max, app.snow.max
            r = app.run()
            assert np.isfinite(r["predicted_volume"]) and r["predicted_volume"] >= 0
            assert r["predicted_intensity"] in ("Low", "Medium", "High")
            assert abs(r["p_Low"] + r["p_Medium"] + r["p_High"] - 1) <= 0.002


def test_render_marks_disagreement_near_threshold(bundle):
    import pandas as pd
    rec = make_record(dt.date(2018, 10, 2), 8, 10, "Clouds", 0, 0, 40, NO_HOLIDAY)
    row = pd.Series({"predicted_volume": 2300, "predicted_intensity": "Low", "intensity_from_volume": "Medium",
                     "p_Low": 0.5, "p_Medium": 0.4, "p_High": 0.1})
    assert re.search(r"Near a class boundary.*Medium", render_result_html(row, rec, bundle))
