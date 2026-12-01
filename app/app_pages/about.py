import streamlit as st

import cache
import ui

res = cache.results()
data = cache.dataset(*cache.thresholds())
s, log, thr = res.summary, res.summary["cleaning_log"], data.thresholds

st.title("About TrafficSense")
st.markdown("TrafficSense predicts two things for an hour on westbound I-94: the **traffic volume** in vehicles per "
            "hour (regression) and a **traffic-intensity class**, Low, Medium or High (classification). The inputs "
            "are the date and hour, the weather, and whether the day is a holiday.")

st.subheader("The problem")
st.markdown("Traffic on a commuter freeway follows strong daily and weekly rhythms that weather and holidays bend. "
            "The aim is to learn those patterns well enough to estimate how busy a future hour will be, and to "
            "judge that estimate honestly on a later year the models never saw.")
st.info(f"The data counts vehicles passing one station (ATR 301, between Minneapolis and St Paul) each hour. It "
        f"does not measure congestion, speed, queues or road capacity. Low, Medium and High are categories derived "
        f"from volume: below {thr.lower:,.0f}, up to {thr.upper:,.0f}, and above, the thirds of training-year "
        "volumes. A High hour is a busy hour, not necessarily a jammed one.", title="Volume, not congestion",
        icon=":material/info:")

st.subheader("Dataset")
ui.facts([
    ("Source", "UCI Machine Learning Repository, Metro Interstate Traffic Volume (dataset 492): Minnesota DoT "
               "counts with OpenWeatherMap weather"),
    ("Raw rows", f"{log['rows_raw']:,}"),
    ("After cleaning", f"{log['rows_clean']:,} hours, one row per hour"),
    ("Period", "Oct 2012 – Sep 2018, with a gap from Aug 2014 to Jun 2015"),
    ("Inputs", "date_time, holiday, temp (K), rain_1h, snow_1h, clouds_all, weather_main"),
    ("Target", "traffic_volume"),
    ("Cleaning", f"{log['exact_duplicates_removed']} exact duplicates and {log['duplicate_timestamps_removed']:,} "
                 "repeated hours removed (an hour is listed once per weather condition, with the same volume); "
                 f"holiday labels spread from midnight to the whole day; {log['temp_zero_kelvin']} readings of 0 K "
                 f"and {log['rain_over_100mm']} rainfall above 100 mm treated as missing"),
    ("Split", f"by time: {s['rows_train']:,} training hours before 1 Oct 2017, {s['rows_test']:,} test hours after"),
], alt="Dataset facts")

st.subheader("Workflow")
st.markdown(
    "1. **Clean**: remove repeated hours, sort by time, spread holiday labels (`trafficsense/data.py`).\n"
    "2. **Split**: train on Oct 2012 – Sep 2017, test on Oct 2017 – Sep 2018, no shuffling.\n"
    "3. **Label**: intensity thresholds from training volumes only (`trafficsense/intensity.py`).\n"
    "4. **Features**: hour, day of week, month, weather, °C temperature, rain, snow, clouds, holiday, weekend and "
    "workday flags, computed inside every saved pipeline (`trafficsense/features.py`).\n"
    "5. **Compare**: four models per task with 5-fold expanding-window time-series cross-validation.\n"
    "6. **Select**: lowest CV RMSE for volume, highest CV macro-F1 for intensity.\n"
    "7. **Test**: score the chosen models once on the test year; save both pipelines and the thresholds to "
    "`models/trafficsense.joblib`.")

st.subheader("Models")
ui.facts([
    ("Linear / Logistic Regression", "linear baselines on one-hot time and weather with scaled numeric inputs"),
    ("Decision Tree", "one tree, depth 12, at least 5 hours per leaf"),
    ("Random Forest", "150 trees, at least 2 hours per leaf"),
    ("Gradient Boosting", "scikit-learn HistGradientBoosting: trees added one by one, each fixing earlier errors"),
    ("Selected", f"{res.selected['regression']} for volume, {res.selected['classification']} for intensity"),
], alt="Model descriptions")

st.subheader("Technology")
ui.facts([("Language", "Python"), ("Machine learning", "scikit-learn pipelines, joblib"),
          ("Data", "pandas, NumPy"), ("Notebook", "Jupyter / Google Colab, matplotlib, seaborn, ipywidgets"),
          ("This app", "Streamlit, Plotly")], alt="Technology stack")

st.subheader("Limitations")
st.markdown(
    "- One counting station in one direction; results do not transfer to other roads.\n"
    "- Volume is not congestion: a High hour can flow freely, and a crash can slow a Low hour.\n"
    "- Weather is observed for the hour, not forecast; a real forecast adds its own error.\n"
    "- The data ends in September 2018, so predictions for later dates assume 2012–2018 patterns still hold.\n"
    "- Events, roadworks and incidents are not inputs.\n"
    "- Some weather categories are rare (Squall has one hour, Smoke 15), so predictions for them rest on little "
    "data.")
