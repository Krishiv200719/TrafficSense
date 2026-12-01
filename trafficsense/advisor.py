"""Turn a prediction into a response: what a traffic control room should do, what drivers can do
instead, and when roadwork would disturb the fewest vehicles.

Honesty rules this module follows:
  * The model forecasts ONE counting station (westbound I-94, MnDOT ATR 301, roughly midway between
    Minneapolis and St Paul). Nothing here predicts volume on any other road or on transit.
  * Operator actions are rule-based responses to the forecast class and weather, written down as
    explicit if-then rules (``Action.rule``) so every recommendation can be traced to its trigger.
  * Roadwork windows come straight from the model's own hourly forecasts.
  * Volume is a count of vehicles, not congestion; the rules key off the volume classes only.

No Streamlit imports: the app and the tests call the same functions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .intensity import IntensityThresholds

# Weather categories in the dataset that mean reduced visibility or slippery roads.
LOW_VISIBILITY = {"Fog", "Mist", "Haze", "Smoke"}
WET = {"Rain", "Drizzle", "Thunderstorm", "Squall"}
SPECIAL_EVENTS = {"State Fair"}  # the dataset's Minnesota State Fair holiday label
NEAR_BOUNDARY = 0.08  # within 8% below the High threshold counts as "about to turn High"

PRIORITY_ORDER = {"Act now": 0, "Prepare": 1, "Routine": 2}


@dataclass(frozen=True)
class Action:
    priority: str          # "Act now" | "Prepare" | "Routine"
    title: str
    detail: str
    rule: str              # the if-then condition that produced it, shown so nothing is a black box


@dataclass(frozen=True)
class Alternative:
    name: str
    kind: str              # "Transit" | "Arterial road" | "Freeway bypass"
    how: str
    caveat: str


@dataclass
class DriverAdvice:
    headline: str
    stay_on_i94: bool
    alternatives: list[Alternative] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Window:
    start: pd.Timestamp
    end: pd.Timestamp      # exclusive: the hour after the last quiet hour
    hours: int
    mean_volume: float
    peak_volume: int

    @property
    def label(self) -> str:
        last = self.end - pd.Timedelta(hours=1)
        same_day = self.start.normalize() == last.normalize()
        end_txt = f"{self.end:%H:00}" if same_day or self.end.hour == 0 else f"{self.end:%a %H:00}"
        return f"{self.start:%a %d %b, %H:00} – {end_txt}"


# --------------------------------------------------------------- control room

def operator_actions(volume: float, intensity: str, thresholds: IntensityThresholds, *, weather: str,
                     rain_mm: float = 0.0, snow_mm: float = 0.0, temp_c: float = 10.0,
                     holiday: str | None = None) -> list[Action]:
    """Rule-based response plan for the traffic control room, most urgent first."""
    if intensity not in ("Low", "Medium", "High"):
        raise ValueError(f"unknown intensity {intensity!r}")
    acts: list[Action] = []
    up = thresholds.upper

    if intensity == "High":
        acts += [
            Action("Act now", "Switch ramp meters to peak timing",
                   "Meter the on-ramps feeding westbound I-94 so merging traffic does not break the main flow.",
                   "IF intensity is High"),
            Action("Act now", "Post an alternate-route message",
                   "Overhead message signs before the St Paul interchanges: 'HEAVY TRAFFIC TO MPLS - "
                   "CONSIDER GREEN LINE OR UNIVERSITY AVE'.", "IF intensity is High"),
            Action("Act now", "Put incident response on standby",
                   "At high volume a single stalled car blocks a lane quickly; stage tow and freeway service "
                   "patrol near the corridor.", "IF intensity is High"),
            Action("Prepare", "Ask Metro Transit for extra Green Line capacity",
                   "The light rail runs parallel to this stretch of I-94; more trains absorb drivers who switch.",
                   "IF intensity is High"),
            Action("Act now", "Hold all planned lane closures",
                   "Any closure now removes capacity at the busiest time; move it to a window in the roadwork "
                   "plan below.", "IF intensity is High"),
        ]
    elif intensity == "Medium":
        acts += [
            Action("Prepare", "Keep alternate-route messages ready",
                   "Draft the sign message so it can go up at once if volume climbs.", "IF intensity is Medium"),
            Action("Routine", "Monitor cameras and detectors",
                   "Normal watch; react to incidents rather than volume.", "IF intensity is Medium"),
            Action("Prepare", "Short closures only",
                   "Lane closures should be brief and finished before volume rises.", "IF intensity is Medium"),
        ]
        if volume >= up * (1 - NEAR_BOUNDARY):
            acts.append(Action("Prepare", "Close to turning High",
                               f"The forecast ({volume:,.0f} veh/h) is within {NEAR_BOUNDARY:.0%} of the High "
                               f"threshold ({up:,.0f}); treat it as High if conditions worsen.",
                               f"IF Medium AND volume ≥ {up * (1 - NEAR_BOUNDARY):,.0f}"))
    else:
        acts += [
            Action("Routine", "Good window for maintenance",
                   "Low volume: lane closures, inspections and sweeping disturb the fewest vehicles now.",
                   "IF intensity is Low"),
            Action("Routine", "Ramp meters off or light timing", "No metering needed at this volume.",
                   "IF intensity is Low"),
        ]

    # Weather overlays apply whatever the class.
    snowy = weather == "Snow" or snow_mm > 0
    if snowy:
        acts.append(Action("Act now" if intensity != "Low" else "Prepare", "Send plows and salt trucks early",
                           "Treat the road before the busy hours; plowing in heavy traffic is slow and risky.",
                           "IF weather is Snow OR snowfall > 0"))
    elif temp_c <= 0 and (weather in WET or rain_mm > 0):
        acts.append(Action("Act now", "Ice risk: pre-treat bridges and ramps",
                           f"Rain at {temp_c:g} °C can freeze on contact.",
                           "IF temperature ≤ 0 °C AND rain"))
    elif weather in WET or rain_mm > 0:
        acts.append(Action("Prepare", "Wet-road message and speed advisory",
                           "Post 'WET ROAD - INCREASE FOLLOWING DISTANCE'; crashes rise in rain.",
                           "IF weather is wet OR rainfall > 0"))
    if weather in LOW_VISIBILITY:
        acts.append(Action("Prepare", "Low-visibility warning",
                           f"{weather}: post a reduced-visibility message and lower advisory speed.",
                           f"IF weather is {weather}"))
    if holiday in SPECIAL_EVENTS:
        acts.append(Action("Prepare", "Event traffic plan",
                           "State Fair traffic: coordinate park-and-ride shuttles and signal timing near the "
                           "fairgrounds.", "IF holiday is State Fair"))
    return sorted(acts, key=lambda a: PRIORITY_ORDER[a.priority])


# ------------------------------------------------------------------- drivers

# Real alternatives to westbound I-94 between St Paul and Minneapolis. The model forecasts none of them.
GREEN_LINE = Alternative(
    "METRO Green Line light rail", "Transit",
    "Union Depot (downtown St Paul) to Target Field (downtown Minneapolis) along University and Washington Aves, "
    "parallel to I-94.",
    "Unaffected by freeway traffic. Trains run about every 15 minutes in the daytime; check metrotransit.org "
    "for times at this hour.")
UNIVERSITY_AVE = Alternative(
    "University Avenue", "Arterial road",
    "The city street running alongside I-94 between the two downtowns.",
    "Signals and a lower speed limit; it also fills up when drivers leave the freeway.")
NORTH_BYPASS = Alternative(
    "I-35E north → MN-36 west → I-35W south", "Freeway bypass",
    "Loops north of the I-94 corridor and enters Minneapolis from the north.",
    "Longer distance; worth it mainly when I-94 is blocked by an incident, not just busy.")
ALTERNATIVES = [GREEN_LINE, UNIVERSITY_AVE, NORTH_BYPASS]
TRANSIT_THIN_HOURS = range(1, 5)  # overnight: light rail service is thin or paused


def driver_advice(intensity: str, hour: int, weather: str = "Clear", snow_mm: float = 0.0) -> DriverAdvice:
    """What a driver who must travel at this hour can do instead of sitting on I-94."""
    if intensity == "High":
        adv = DriverAdvice("I-94 westbound is forecast High. These routes avoid it.", stay_on_i94=False,
                           alternatives=list(ALTERNATIVES))
    elif intensity == "Medium":
        adv = DriverAdvice("I-94 is forecast Medium. Staying on it is reasonable; the Green Line is the "
                           "back-up if an incident is reported.", stay_on_i94=True, alternatives=[GREEN_LINE])
    elif intensity == "Low":
        return DriverAdvice("I-94 is forecast Low. No need to change route.", stay_on_i94=True)
    else:
        raise ValueError(f"unknown intensity {intensity!r}")
    if hour in TRANSIT_THIN_HOURS:
        adv.notes.append("Light rail service is thin or paused overnight; check the schedule before relying on it.")
    if weather == "Snow" or snow_mm > 0:
        adv.notes.append("In snow the light rail avoids slippery roads entirely; road bypasses add distance on "
                         "untreated lanes.")
    adv.notes.append("The model forecasts only this I-94 station; it does not predict traffic on these "
                     "alternatives.")
    return adv


# ----------------------------------------------------------------- roadwork

def quiet_windows(forecast: pd.DataFrame, thresholds: IntensityThresholds, min_hours: int = 3,
                  limit: int = 5) -> list[Window]:
    """Runs of consecutive forecast hours below the Low/Medium boundary, longest and quietest first.

    ``forecast`` needs ``date_time`` (hourly, consecutive) and ``predicted_volume``."""
    if min_hours < 1:
        raise ValueError("min_hours must be at least 1")
    f = forecast[["date_time", "predicted_volume"]].copy()
    f["date_time"] = pd.to_datetime(f["date_time"])
    f = f.sort_values("date_time").reset_index(drop=True)
    quiet = f["predicted_volume"] < thresholds.lower
    gap = f["date_time"].diff() != pd.Timedelta(hours=1)
    run_id = (quiet.ne(quiet.shift()) | gap).cumsum()
    out: list[Window] = []
    for _, g in f[quiet].groupby(run_id[quiet]):
        if len(g) >= min_hours:
            out.append(Window(g["date_time"].iloc[0], g["date_time"].iloc[-1] + pd.Timedelta(hours=1), len(g),
                              float(g["predicted_volume"].mean()), int(g["predicted_volume"].max())))
    out.sort(key=lambda w: (-w.hours, w.mean_volume))
    return out[:limit]
