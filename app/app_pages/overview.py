import streamlit as st

import cache
import charts
import services
import ui
from trafficsense.intensity import to_intensity

res = cache.results()
data = cache.dataset(*cache.thresholds())
df, thr = data.frame, data.thresholds
reg = res.regression.loc[res.selected["regression"]]
cls = res.classification.loc[res.selected["classification"]]

st.title("TrafficSense")
st.markdown("How busy will westbound I-94 between Minneapolis and St Paul be in a given hour? TrafficSense "
            "predicts the **traffic volume** and a **Low / Medium / High** intensity class from the date, hour, "
            "weather and holidays, using six years of hourly counts.")

with st.container(horizontal=True, key="kpis"):
    st.metric("Hours of data", f"{len(df):,}", border=True,
              help=f"{data.raw_rows:,} raw rows before removing repeated hours. {services.MONTH_NAMES[9]} 2012 "
                   "to Sep 2018, with a gap from Aug 2014 to Jun 2015 in the source.")
    st.metric("Volume model", res.selected["regression"], border=True,
              help="Chosen by lowest cross-validated RMSE on the training years.")
    st.metric("Test-year error (RMSE)", f"{reg['RMSE']:,.0f} veh/h", border=True,
              help=f"MAE {reg['MAE']:,.0f} veh/h, R² {reg['R2']:.3f} on Oct 2017 – Sep 2018, scored once "
                   "after selection.")
    st.metric("Intensity accuracy", f"{cls['Accuracy']:.1%}", border=True,
              help=f"{res.selected['classification']} classifier. Macro F1 {cls['F1']:.3f}; "
                   f"{cls['Recall_High']:.1%} of High hours found. Test year Oct 2017 – Sep 2018.")
st.caption(f"Intensity model: {res.selected['classification']}. Test-year figures come from reports/summary.json "
           f"({res.summary['rows_test']:,} hours never used for training or model selection).")

left, right = st.columns([1.05, 1], gap="large")
with left:
    st.subheader("A day on I-94")
    kind = st.segmented_control("Day type", ["Weekday", "Weekend"], default="Weekday", required=True,
                                key="ov_day", label_visibility="collapsed")
    sub = df[df["day_type"] == kind]
    prof = services.hourly_profile(sub)
    labels = to_intensity(prof["mean"], thr)
    st.caption(f"Average observed volume for each hour of a {kind.lower()}, all years "
               f"({sub['date_time'].dt.normalize().nunique():,} days). The class is the one the average falls in.")
    ui.chart(charts.timetable(prof["hour"], prof["mean"], labels, thr, vmax=float(services.hourly_profile(df)
                                                                                  ["mean"].max()) * 1.25),
             alt=f"Average traffic volume by hour on a {kind.lower()}", key="ov_timetable")

with right:
    st.subheader("Volume and its three classes")
    st.caption(f"Every hour in the dataset. Low is below {thr.lower:,.0f} vehicles per hour and High is "
               f"{thr.upper:,.0f} or more: the thirds of the training years' volumes.")
    ui.chart(charts.volume_histogram(df["traffic_volume"], thr),
             alt="Histogram of hourly traffic volume coloured by intensity class", key="ov_hist")
    st.caption("Share of hours in each class. The training years split into thirds by construction; the test "
               "year is shown as it fell.")
    ui.chart(charts.intensity_split(services.intensity_counts(df)),
             alt="Share of Low, Medium and High hours in training and test periods", key="ov_split")

    dts = services.day_type_summary(df).set_index("day_type")
    st.subheader("Weekdays against weekends")
    with st.container(horizontal=True):
        st.metric("Weekday average", f"{dts.loc['Weekday', 'mean_volume']:,.0f}", border=True,
                  help="Mean vehicles per hour across all weekday hours.")
        st.metric("Weekend average", f"{dts.loc['Weekend', 'mean_volume']:,.0f}", border=True,
                  help="Mean vehicles per hour across all weekend hours.")
        st.metric("High hours, weekday / weekend",
                  f"{dts.loc['Weekday', 'share_high']:.0%} / {dts.loc['Weekend', 'share_high']:.0%}", border=True)
