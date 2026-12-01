"""Streamlit frontend: services use the saved artifacts, and every page renders without errors."""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
MODEL = ROOT / "models" / "trafficsense.joblib"
pytest.importorskip("streamlit")
pytest.importorskip("plotly")
sys.path.insert(0, str(APP))

import services  # noqa: E402
from trafficsense.data import RAW_DATA_PATH  # noqa: E402
from trafficsense.predict import EXAMPLE_RECORDS, predict  # noqa: E402

needs_artifacts = pytest.mark.skipif(not (MODEL.exists() and RAW_DATA_PATH.exists()),
                                     reason="saved model or dataset missing")


@pytest.fixture(scope="module")
def bundle():
    return services.load_model()


@pytest.fixture(scope="module")
def data(bundle):
    return services.load_dataset(bundle["thresholds"])


# ------------------------------------------------------------------ services

@needs_artifacts
def test_results_and_selection_match_saved_bundle(bundle):
    res = services.load_results()
    assert res.selected == bundle["selected_models"] == res.summary["selected_models"]
    assert res.summary["thresholds"] == bundle["thresholds"]
    assert list(res.regression.index) == ["Linear Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]
    assert list(res.classification.index) == ["Logistic Regression", "Decision Tree", "Random Forest",
                                              "Gradient Boosting"]


@needs_artifacts
def test_dataset_matches_training_data(data, bundle):
    s = services.load_summary()
    assert len(data.frame) == s["cleaning_log"]["rows_clean"]
    assert len(data.train) == s["rows_train"] and len(data.test) == s["rows_test"]
    assert data.raw_rows == s["cleaning_log"]["rows_raw"]
    # Thresholds shown in the app are the training tertiles, i.e. a third of training hours per class
    shares = data.train["intensity"].value_counts(normalize=True)
    assert np.allclose(shares.to_numpy(), 1 / 3, atol=0.002)


@needs_artifacts
def test_rescoring_saved_models_reproduces_reported_metrics(bundle, data):
    ev = services.evaluate_on_test(bundle, data)
    reported = services.load_summary()["test_metrics"]
    for k, v in reported["regression"].items():
        assert ev.regression[k] == pytest.approx(v, rel=1e-9)
    for k, v in reported["classification"].items():
        assert ev.classification[k] == pytest.approx(v, rel=1e-9)
    assert ev.confusion.to_numpy().sum() == len(data.test)


@needs_artifacts
def test_form_prediction_equals_package_prediction(bundle):
    """The app's request path must give exactly what trafficsense.predict gives for the same raw row."""
    ex = EXAMPLE_RECORDS[0]  # 2018-10-02 08:00, 283 K, Clouds, 40 % clouds
    req = services.PredictionRequest(date=dt.date(2018, 10, 2), hour=8, temp_c=283.0 - 273.15, weather="Clouds",
                                     rain_mm=0.0, snow_mm=0.0, clouds_pct=40)
    assert services.validate(req, bundle).ok
    got = services.predict_request(req, bundle)
    want = predict([ex], bundle).iloc[0]
    assert got["predicted_volume"] == want["predicted_volume"] == 5783
    assert got["predicted_intensity"] == want["predicted_intensity"] == "High"


@needs_artifacts
def test_day_profile_uses_same_pipeline(bundle):
    req = services.PredictionRequest(date=dt.date(2018, 10, 2), hour=8, temp_c=9.85, weather="Clouds",
                                     rain_mm=0.0, snow_mm=0.0, clouds_pct=40)
    day = services.predict_day(req, bundle)
    assert list(day["hour"]) == list(range(24))
    assert day.loc[8, "predicted_volume"] == services.predict_request(req, bundle)["predicted_volume"]
    assert (day["predicted_volume"] >= 0).all()


@needs_artifacts
def test_validation_rejects_bad_inputs(bundle):
    bad = services.PredictionRequest(date=None, hour=24, temp_c=80, weather="Sunny", rain_mm=-1, snow_mm=50,
                                     clouds_pct=140, holiday="Easter")
    v = services.validate(bad, bundle)
    assert not v.ok
    text = " ".join(v.errors)
    for word in ("date", "Time", "Temperature", "Rainfall", "Snowfall", "Cloud cover", "Weather", "Holiday"):
        assert word in text
    nan = services.PredictionRequest(date=dt.date(2018, 1, 1), hour=8, temp_c=float("nan"), weather="Clear",
                                     rain_mm=0, snow_mm=0, clouds_pct=0)
    assert not services.validate(nan, bundle).ok


@needs_artifacts
def test_validation_warns_on_odd_combinations(bundle, data):
    req = services.PredictionRequest(date=dt.date(2018, 7, 4), hour=8, temp_c=25, weather="Clear", rain_mm=3,
                                     snow_mm=0.8, clouds_pct=0, holiday="Christmas Day")
    v = services.validate(req, bundle, data)
    assert v.ok and len(v.warnings) == 4


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(services.ModelUnavailable, match="python -m trafficsense.training"):
        services.load_model(tmp_path / "nope.joblib")


# --------------------------------------------------------------------- pages

PAGES = {"overview": "app_pages/overview.py", "prediction": "app_pages/prediction.py",
         "analytics": "app_pages/analytics.py", "models": "app_pages/models.py", "about": "app_pages/about.py"}


def _app(page: str = "overview"):
    """The real entry point (navigation, sidebar, error handling) switched to one page."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=180).run()
    if page != "overview":
        at.switch_page(PAGES[page]).run()
    return at


def _ok(at):
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@needs_artifacts
@pytest.mark.parametrize("page", list(PAGES))
def test_page_renders_without_errors(page):
    at = _app(page)
    _ok(at)
    assert at.title
    if page != "prediction":  # the prediction page shows results only after the button is pressed
        assert len(at.get("plotly_chart")) + len(at.table) > 0


@needs_artifacts
def test_prediction_waits_for_submit_then_predicts():
    at = _app("prediction")
    assert not at.metric and at.info  # nothing predicted until the button is pressed
    at.selectbox(key="in_hour").set_value(3).run()
    assert not at.metric  # changing an input inside the form does not predict
    at.selectbox(key="in_hour").set_value(8)
    at.number_input(key="in_temp").set_value(283.0 - 273.15)
    at.button(key="predict").click().run()
    _ok(at)
    values = {m.label: m.value for m in at.metric}
    assert values["Predicted volume, vehicles per hour"] == "5,783"  # = trafficsense.predict on EXAMPLE_RECORDS[0]
    assert values["Predicted intensity"] == "High"


@needs_artifacts
@pytest.mark.parametrize("key,value,expect", [
    ("in_date", dt.date(2018, 10, 7), "2018-10-07 08:00:00"), ("in_hour", 17, "2018-10-02 17:00:00"),
    ("in_weather", "Snow", "Snow"), ("in_holiday", "Labor Day", "Labor Day"), ("in_temp", -15.5, "257.65 K"),
    ("in_rain", 4.2, "4.2 mm"), ("in_snow", 0.3, "0.3 mm"), ("in_clouds", 90, "90 %")])
def test_every_prediction_input_reaches_the_model(key, value, expect):
    at = _app("prediction")
    widget = next(w for w in [*at.date_input, *at.selectbox, *at.number_input, *at.slider] if w.key == key)
    widget.set_value(value)
    at.button(key="predict").click().run()
    _ok(at)
    sent = at.table[0].value.to_string()
    assert expect in sent


@needs_artifacts
def test_overview_day_type_switch_changes_the_timetable():
    at = _app("overview")
    weekday = at.get("plotly_chart")[0].proto.spec
    at.segmented_control(key="ov_day").set_value("Weekend").run()
    _ok(at)
    assert at.get("plotly_chart")[0].proto.spec != weekday


@needs_artifacts
def test_analytics_filters_change_the_selection():
    at = _app("analytics")
    count = lambda: next(c.value for c in at.caption if "selected" in c.value)
    full = count()
    at.select_slider(key="an_years").set_value((2016, 2017)).run(); years = count()
    at.segmented_control(key="an_days").set_value("Weekdays").run(); weekdays = count()
    at.toggle(key="an_holidays").set_value(True).run(); no_hol = count()
    _ok(at)
    assert len({full, years, weekdays, no_hol}) == 4 and "40,575" in full


@needs_artifacts
def test_model_page_task_switch_and_week_picker():
    at = _app("models")
    assert any("lowest cross-validated error" in h.value for h in at.subheader)
    before = next(c.value for c in at.caption if "mean absolute error" in c.value)
    at.date_input(key="mp_week").set_value(dt.date(2017, 12, 25)).run()
    after = next(c.value for c in at.caption if "mean absolute error" in c.value)
    assert before != after and "25 Dec" in after
    at.segmented_control(key="mp_task").set_value("Intensity (classification)").run()
    _ok(at)
    assert any("highest cross-validated F1" in h.value for h in at.subheader)


# ------------------------------------------------- graphs required by the project brief

@needs_artifacts
def test_brief_eda_charts_are_on_the_analytics_page():
    at = _app("analytics")
    _ok(at)
    alts = " ".join(c.proto.alt for c in at.get("plotly_chart")).lower()
    for kind in ("histogram", "box plot", "scatter plot", "count plot", "correlation heatmap", "pair plot",
                 "by day of the week", "by hour of day", "monthly"):
        assert kind in alts or kind in " ".join(c.proto.alt.lower() for c in _app("overview").get("plotly_chart")), kind
    insights = [m.value for m in at.markdown if m.value.startswith("**Insight.**")]
    assert len(insights) >= 10  # every analytics chart is followed by its insight


@needs_artifacts
def test_correlation_matrix_matches_pandas(data):
    corr = services.correlation_matrix(data.frame)
    assert np.allclose(corr.to_numpy(), corr.to_numpy().T) and np.allclose(np.diag(corr), 1)
    assert corr.loc["Volume", "Hour"] == pytest.approx(data.frame["traffic_volume"].corr(data.frame["hour"]))


@needs_artifacts
def test_pair_rows_are_real_hours(data):
    rows, step = services.pair_rows(data.frame, limit=6000)
    assert step == 7 and len(rows) <= 6000
    assert rows.index.isin(data.frame.index).all()  # a subset of real rows, nothing synthesised


@needs_artifacts
def test_feature_importance_reproduces_the_notebook(bundle, data):
    imp = services.permutation_importance_test(bundle, data).round(1)
    # values printed by notebooks/TrafficSense.ipynb (permutation importance cell)
    assert imp.to_dict() == {"date_time": 2331.1, "holiday": 106.3, "temp": 32.1, "weather_main": 7.1,
                             "rain_1h": 0.7, "snow_1h": 0.0, "clouds_all": -1.3}


@needs_artifacts
def test_model_page_reports_mse_and_diagnostics():
    at = _app("models")
    _ok(at)
    cols = list(at.dataframe[0].value.columns)
    assert {"Test MAE", "Test MSE", "Test RMSE", "Test R²"} <= set(cols)
    alts = [c.proto.alt for c in at.get("plotly_chart")]
    assert any("predicted against actual" in a.lower() for a in alts)
    assert any("prediction errors" in a.lower() for a in alts)
    assert any("importance" in a.lower() for a in alts)
    assert any("Which metric matters most" in m.value for m in at.markdown)


@needs_artifacts
def test_predict_week_covers_seven_days_with_holiday_on_first_day_only(bundle):
    req = services.PredictionRequest(date=dt.date(2018, 12, 25), hour=8, temp_c=-5, weather="Snow", rain_mm=0,
                                     snow_mm=0.2, clouds_pct=90, holiday="Christmas Day")
    week = services.predict_week(req, bundle)
    assert len(week) == 24 * 7 and week["date_time"].is_monotonic_increasing
    day = services.predict_day(req, bundle)
    assert week["predicted_volume"].iloc[:24].tolist() == day["predicted_volume"].tolist()


@needs_artifacts
def test_prediction_page_shows_response_plan():
    at = _app("prediction")
    at.number_input(key="in_temp").set_value(283.0 - 273.15)
    at.button(key="predict").click().run()  # Tue 08:00, forecast High
    _ok(at)
    text = " ".join(m.value for m in at.markdown)
    assert "Switch ramp meters to peak timing" in text
    assert "METRO Green Line light rail" in text
    assert any("forecast High" in w.value for w in at.warning)
    assert [h.value for h in at.header] == ["What to do about it"]
    assert len(at.get("plotly_chart")) == 3  # day timetable, roadwork week, day vs history
