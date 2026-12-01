import datetime as dt

import pandas as pd
import streamlit as st

import cache
import charts
import services
import ui
from trafficsense import advisor
from trafficsense.app import HOLIDAYS, NO_HOLIDAY, weather_options
from trafficsense.intensity import INTENSITY_LABELS

bundle = cache.model()
data = cache.dataset(*cache.thresholds())
thr = data.thresholds
weathers = weather_options(bundle)

st.title("Predict an hour")
st.markdown("Pick an hour and its weather. The saved pipelines apply the training feature engineering and "
            "preprocessing, then predict the volume and the intensity class.")

with st.form("predict_form", border=True, enter_to_submit=False):
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    date = c1.date_input("Date", value=dt.date(2018, 10, 2), format="YYYY-MM-DD", key="in_date",
                         min_value=dt.date(2012, 1, 1), max_value=dt.date(2035, 12, 31))
    hour = c2.selectbox("Time", list(range(24)), index=8, format_func=lambda h: f"{h:02d}:00", key="in_hour",
                        help="The model works on whole hours.")
    weather = c3.selectbox("Weather", weathers, index=weathers.index("Clouds") if "Clouds" in weathers else 0,
                           key="in_weather", help="Conditions the saved model was trained on.")
    holiday = c4.selectbox("Holiday", [NO_HOLIDAY, *HOLIDAYS], key="in_holiday",
                           help="US public holidays as named in the dataset, plus the Minnesota State Fair.")
    c5, c6, c7, c8 = st.columns(4, gap="medium")
    lo_t, hi_t = services.TEMP_RANGE_C
    temp = c5.number_input("Temperature (°C)", min_value=lo_t, max_value=hi_t, value=10.0, step=0.5, key="in_temp",
                           help="Converted to Kelvin, the dataset's unit, before prediction.")
    rain = c6.number_input("Rain (mm/h)", min_value=0.0, max_value=services.RAIN_RANGE_MM[1], value=0.0, step=0.1,
                           format="%.1f", key="in_rain")
    snow = c7.number_input("Snow (mm/h)", min_value=0.0, max_value=services.SNOW_RANGE_MM[1], value=0.0,
                           step=0.05, format="%.2f", key="in_snow",
                           help="The dataset never records more than 0.51 mm/h of snow.")
    clouds = c8.slider("Cloud cover (%)", 0, 100, 40, step=5, key="in_clouds")
    submitted = st.form_submit_button("Predict traffic", type="primary", icon=":material/arrow_forward:",
                                      key="predict")

if submitted:
    st.session_state["prediction_request"] = services.PredictionRequest(
        date=date, hour=int(hour), temp_c=float(temp), weather=weather, rain_mm=float(rain), snow_mm=float(snow),
        clouds_pct=int(clouds), holiday=holiday)

req = st.session_state.get("prediction_request")
if req is None:
    st.info("Set the inputs and press **Predict traffic**. The default is Tuesday 2 October 2018 at 08:00, a "
            "morning rush hour in the test year.", icon=":material/info:")
    st.stop()

check = services.validate(req, bundle, data)
if not check.ok:
    st.error("\n".join(f"- {m}" for m in check.errors), title="The prediction could not run",
             icon=":material/error:")
    st.stop()
try:
    row = services.predict_request(req, bundle)
    day = services.predict_day(req, bundle)
except ValueError as err:
    st.error(str(err), title="The model rejected these inputs", icon=":material/error:")
    st.stop()
for w in check.warnings:
    st.warning(w, title="Unusual input", icon=":material/warning:")

label = str(row["predicted_intensity"])
when = pd.Timestamp(row["date_time"])
models = bundle["selected_models"]

left, right = st.columns([1, 1.15], gap="large")
with left:
    st.subheader(f"{when:%A %d %B %Y}, {when:%H:00}")
    with st.container(horizontal=True, gap="large", key="poster_result"):
        st.metric("Predicted volume, vehicles per hour", f"{int(row['predicted_volume']):,}",
                  help=f"{models['regression']} regressor.")
        with st.container(key=f"poster_intensity_{label.lower()}", width="content"):
            st.metric("Predicted intensity", label, help=f"{models['classification']} classifier.")
    if row["intensity_from_volume"] != label:
        st.caption(f"Close to a class boundary: the predicted volume alone falls in {row['intensity_from_volume']}; "
                   f"the classifier says {label}.")
    st.markdown(f"**How sure the {models['classification']} classifier is**")
    for lab in INTENSITY_LABELS:
        p = float(row[f"p_{lab}"])
        st.progress(p, text=f"{lab}  {p:.0%}")
    st.caption(f"Classes: Low below {thr.lower:,.0f}, Medium {thr.lower:,.0f} – {thr.upper - 1:,.0f}, High "
               f"{thr.upper:,.0f}+ vehicles per hour (thirds of training-year volumes). Volume is a count of "
               "vehicles, not a measure of congestion.")

with right:
    st.subheader("The whole day under these conditions")
    st.caption(f"The same saved models for every hour of {req.date:%A %d %B}, weather held fixed. "
               f"{when:%H:00} is marked.")
    ui.chart(charts.timetable(day["hour"], day["predicted_volume"], day["predicted_intensity"], thr,
                              selected=req.hour, vmax=float(data.frame["traffic_volume"].max()), row_px=26),
             alt="Predicted traffic volume for every hour of the chosen day", key="pr_timetable")

st.header("What to do about it", divider="gray")
st.caption("A forecast only matters if someone acts on it. The control-room plan and driver advice are explicit "
           "if-then rules applied to the forecast above; the roadwork windows come from the model's own hourly "
           "forecasts. The model covers one station on westbound I-94, not the alternative routes.")

PRIORITY_BADGE = {"Act now": ":red-badge[Act now]", "Prepare": ":orange-badge[Prepare]",
                  "Routine": ":gray-badge[Routine]"}
ops_col, drv_col = st.columns(2, gap="large")
with ops_col:
    st.subheader("Traffic control room")
    acts = advisor.operator_actions(float(row["predicted_volume"]), label, thr, weather=req.weather,
                                    rain_mm=req.rain_mm, snow_mm=req.snow_mm, temp_c=req.temp_c,
                                    holiday=None if req.holiday == NO_HOLIDAY else req.holiday)
    for act in acts:
        with st.container(border=True):
            st.markdown(f"{PRIORITY_BADGE[act.priority]} **{act.title}**")
            st.markdown(act.detail)
            st.caption(f"Rule: {act.rule}")

with drv_col:
    st.subheader("Drivers who must travel now")
    adv = advisor.driver_advice(label, req.hour, weather=req.weather, snow_mm=req.snow_mm)
    (st.success if adv.stay_on_i94 else st.warning)(f"**{adv.headline}**",
                                                  icon=":material/check_circle:" if adv.stay_on_i94
                                                  else ":material/alt_route:")
    for alt in adv.alternatives:
        with st.container(border=True):
            st.markdown(f":gray-badge[{alt.kind}] **{alt.name}**")
            st.markdown(alt.how)
            st.caption(alt.caveat)
    for note in adv.notes:
        st.caption(note)

st.subheader("Roadwork planning: quietest windows in the next 7 days")
week = services.predict_week(req, bundle)
windows = advisor.quiet_windows(week, thr, min_hours=3, limit=3)
st.caption(f"Model forecast for every hour from {req.date:%a %d %b}, weather held at the chosen conditions (the real "
           f"weather is unknown that far ahead). A window is 3 or more consecutive hours forecast Low (below "
           f"{thr.lower:,.0f} veh/h); the longest are outlined.")
plan_chart, plan_list = st.columns([1.6, 1], gap="large")
with plan_chart:
    ui.chart(charts.week_windows(week, windows), alt="Forecast volume for the next seven days with the quietest "
             "windows outlined", key="pr_week")
with plan_list:
    if not windows:
        st.info("No run of 3 or more Low hours in the next 7 days under these conditions.", icon=":material/info:")
    for i, w in enumerate(windows, 1):
        with st.container(border=True):
            st.markdown(f"**{i}. {w.label}**")
            st.caption(f"{w.hours} hours · average {w.mean_volume:,.0f} veh/h · busiest hour {w.peak_volume:,} veh/h")

weekend = req.date.weekday() >= 5
kind = ("holiday " if req.holiday != NO_HOLIDAY else "") + ("weekend" if weekend else "weekday")
st.subheader(f"Compared with observed {kind}s")
st.caption("Predicted day (black) against the median and middle 50% of observed volumes on the same kind of day "
           "in the training years.")
hist = services.historical_hour_profile(data, weekend=weekend, holiday=req.holiday != NO_HOLIDAY)
ui.chart(charts.day_vs_history(day, hist, req.hour), alt="Predicted day against observed history",
         key="pr_history")

a, b = st.columns(2, gap="large")
with a:
    st.subheader("Sent to the model")
    rec = services.to_record(req)
    ui.facts([("date_time", rec["date_time"]),
              ("holiday", rec["holiday"] or "none"),
              ("weather_main", rec["weather_main"]),
              ("temp", f"{rec['temp']} K  ({req.temp_c:g} °C)"),
              ("rain_1h", f"{rec['rain_1h']:g} mm"),
              ("snow_1h", f"{rec['snow_1h']:g} mm"),
              ("clouds_all", f"{rec['clouds_all']} %")],
             alt="The raw input row sent to the saved model")
with b:
    st.subheader("Models used")
    ui.facts([("Volume", f"{models['regression']} regressor"),
              ("Intensity", f"{models['classification']} classifier"),
              ("Selected by", "time-series cross-validation on training years only"),
              ("Training period", f"{bundle['train_period'][0][:10]} to {bundle['train_period'][1][:10]}"),
              ("Day type", f"{req.date:%A}" + (", weekend" if weekend else ", weekday"))],
             alt="Which saved models produced this prediction")
