"""Response layer: operator rules, driver redirection and roadwork windows."""
import pandas as pd
import pytest

from trafficsense.advisor import (ALTERNATIVES, GREEN_LINE, PRIORITY_ORDER, driver_advice, operator_actions,
                                  quiet_windows)
from trafficsense.intensity import IntensityThresholds

THR = IntensityThresholds(2255.0, 4584.0)


def titles(acts):
    return [a.title for a in acts]


# ------------------------------------------------------------- control room

def test_high_triggers_full_response_and_holds_closures():
    acts = operator_actions(5600, "High", THR, weather="Clouds")
    t = titles(acts)
    assert "Switch ramp meters to peak timing" in t
    assert "Post an alternate-route message" in t
    assert "Hold all planned lane closures" in t
    assert "Good window for maintenance" not in t


def test_low_suggests_maintenance_not_metering():
    t = titles(operator_actions(800, "Low", THR, weather="Clear"))
    assert "Good window for maintenance" in t
    assert "Switch ramp meters to peak timing" not in t


def test_medium_near_high_threshold_warns_of_escalation():
    near = titles(operator_actions(4500, "Medium", THR, weather="Clear"))
    far = titles(operator_actions(3000, "Medium", THR, weather="Clear"))
    assert "Close to turning High" in near
    assert "Close to turning High" not in far


@pytest.mark.parametrize("kw, expected", [
    (dict(weather="Snow", snow_mm=0.2, temp_c=-5), "Send plows and salt trucks early"),
    (dict(weather="Rain", rain_mm=1.0, temp_c=-1), "Ice risk: pre-treat bridges and ramps"),
    (dict(weather="Rain", rain_mm=1.0, temp_c=12), "Wet-road message and speed advisory"),
    (dict(weather="Fog"), "Low-visibility warning"),
    (dict(weather="Clear", holiday="State Fair"), "Event traffic plan"),
])
def test_weather_and_event_overlays(kw, expected):
    assert expected in titles(operator_actions(3000, "Medium", THR, **kw))


def test_actions_sorted_by_priority_and_every_action_states_its_rule():
    acts = operator_actions(5600, "High", THR, weather="Snow", snow_mm=0.3, temp_c=-4)
    ranks = [PRIORITY_ORDER[a.priority] for a in acts]
    assert ranks == sorted(ranks)
    assert all(a.rule.startswith("IF ") for a in acts)


def test_unknown_intensity_rejected():
    with pytest.raises(ValueError):
        operator_actions(1000, "Extreme", THR, weather="Clear")
    with pytest.raises(ValueError):
        driver_advice("Extreme", 8)


# ------------------------------------------------------------------ drivers

def test_high_redirects_to_all_alternatives():
    adv = driver_advice("High", 8)
    assert not adv.stay_on_i94
    assert adv.alternatives == ALTERNATIVES
    assert any("does not predict" in n for n in adv.notes)  # honesty caveat always shown


def test_medium_keeps_route_with_transit_backup_and_low_needs_nothing():
    med = driver_advice("Medium", 8)
    assert med.stay_on_i94 and med.alternatives == [GREEN_LINE]
    low = driver_advice("Low", 3)
    assert low.stay_on_i94 and not low.alternatives


def test_overnight_and_snow_notes():
    assert any("overnight" in n for n in driver_advice("High", 2).notes)
    assert not any("overnight" in n for n in driver_advice("High", 8).notes)
    assert any("snow" in n.lower() for n in driver_advice("High", 8, weather="Snow").notes)


# ----------------------------------------------------------------- roadwork

def _forecast(volumes, start="2018-10-02 00:00"):
    return pd.DataFrame({"date_time": pd.date_range(start, periods=len(volumes), freq="h"),
                         "predicted_volume": volumes})


def test_quiet_windows_find_consecutive_low_hours():
    vols = [500, 400, 300, 3000, 5000, 600, 700, 800, 900, 4000, 1000]
    w = quiet_windows(_forecast(vols), THR, min_hours=3)
    assert [x.hours for x in w] == [4, 3]       # longest first
    assert w[0].start == pd.Timestamp("2018-10-02 05:00") and w[0].end == pd.Timestamp("2018-10-02 09:00")
    assert w[0].peak_volume == 900 and w[1].mean_volume == pytest.approx(400)


def test_quiet_windows_respect_min_hours_and_limit():
    vols = [100, 5000] * 10
    assert quiet_windows(_forecast(vols), THR, min_hours=2) == []
    assert len(quiet_windows(_forecast(vols), THR, min_hours=1, limit=3)) == 3
    with pytest.raises(ValueError):
        quiet_windows(_forecast(vols), THR, min_hours=0)


def test_quiet_windows_do_not_bridge_time_gaps():
    f = pd.concat([_forecast([100, 100], "2018-10-02 00:00"), _forecast([100, 100], "2018-10-02 05:00")])
    assert quiet_windows(f, THR, min_hours=3) == []


def test_window_label_crosses_midnight():
    w = quiet_windows(_forecast([5000] * 22 + [100] * 6), THR)[0]
    assert w.label == "Tue 02 Oct, 22:00 – Wed 04:00"
