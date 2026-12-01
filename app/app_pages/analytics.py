import streamlit as st

import cache
import charts
import services
import ui

data = cache.dataset(*cache.thresholds())
full = data.frame

st.title("Traffic analytics")
st.markdown("How hourly volume varies with the clock, the calendar, the weather and the temperature. Every chart "
            "is computed from the cleaned dataset, one row per hour.")

years = sorted(int(y) for y in full["year"].unique())
with st.container(horizontal=True, vertical_alignment="bottom", gap="large", key="filters"):
    yr = st.select_slider("Years", options=years, value=(years[0], years[-1]), key="an_years", width=360)
    day_filter = st.segmented_control("Days", ["All days", "Weekdays", "Weekends"], default="All days",
                                      required=True, key="an_days")
    skip_hol = st.toggle("Exclude holidays", value=False, key="an_holidays")

df = full[(full["year"] >= yr[0]) & (full["year"] <= yr[1])]
if day_filter == "Weekdays":
    df = df[df["day_type"] == "Weekday"]
elif day_filter == "Weekends":
    df = df[df["day_type"] == "Weekend"]
if skip_hol:
    df = df[~df["is_holiday"]]

if len(df) < 24 * 7:
    st.warning("Fewer than a week of hours match these filters. Widen the year range or the day filter.",
               title="Not enough data", icon=":material/filter_alt_off:")
    st.stop()
st.caption(f"**{len(df):,} hours** selected, {df['date_time'].min():%b %Y} – {df['date_time'].max():%b %Y}.")

c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader("By hour of day")
    st.caption("Mean volume, with the middle 50% of hours shaded.")
    ui.chart(charts.hourly_single(services.hourly_profile(df)), alt="Mean traffic volume by hour of day",
             key="an_hour")
    st.markdown(f"**Insight.** {services.insight_hour(df)}")
with c2:
    st.subheader("By day of the week")
    st.caption("Mean vehicles per hour; weekend days in grey.")
    ui.chart(charts.day_of_week_bars(df), alt="Mean traffic volume by day of the week", key="an_dow")
    st.markdown(f"**Insight.** {services.insight_dow(df)}")

st.subheader("Day and hour together")
st.caption("Mean volume for each hour of each day of the week; darker is busier.")
ui.chart(charts.hour_day_heatmap(df), alt="Heatmap of mean volume by weekday and hour", key="an_heat")

st.subheader("How the variables relate")
st.markdown("**Correlation heatmap**")
st.caption("Pearson correlation between the target and the numeric inputs for the selected hours; red is "
           "positive, blue negative.")
corr = services.correlation_matrix(df)
ui.chart(charts.correlation_heatmap(corr), alt="Correlation heatmap of volume and numeric inputs", key="an_corr")
st.markdown(f"**Insight.** {services.insight_correlation(corr)}")
st.markdown("**Pair plot**")
rows, step = services.pair_rows(df)
st.caption("Every pair of volume, hour, temperature and cloud cover, one dot per hour coloured by intensity "
           "class" + (f"; one hour in every {step}, in time order, is drawn ({len(rows):,} of {len(df):,}) to keep the "
                      "page responsive." if step > 1 else "."))
ui.chart(charts.pair_plot(rows, services.PAIR_COLUMNS), alt="Pair plot of volume, hour, temperature and clouds",
         key="an_pair")
st.markdown(f"**Insight.** {services.insight_pair(df)}")

st.subheader("How often each weather condition occurs")
st.caption("Count plot: number of hours per recorded condition, split by intensity class.")
counts = services.weather_intensity_counts(df)
ui.chart(charts.count_plot(counts), alt="Count plot of hours per weather condition by intensity", key="an_count")
st.markdown(f"**Insight.** {services.insight_counts(counts)}")

st.subheader("Month by month")
st.caption("Mean hourly volume per calendar month. Months with fewer than 200 recorded hours are left out, "
           "including the source's gap from Aug 2014 to Jun 2015.")
series = services.monthly_series(df)
by_month = df.groupby("month")["traffic_volume"].mean().rename("mean").reset_index()
by_month["label"] = by_month["month"].map(lambda m: services.MONTH_NAMES[m - 1])
if series["mean_volume"].notna().any():
    ui.chart(charts.monthly_trend(series, by_month), alt="Monthly mean traffic volume over time and by month",
             key="an_month")
    st.markdown(f"**Insight.** {services.insight_month(series, by_month)}")
else:
    st.info("No month in the selection has 200 or more recorded hours.", icon=":material/info:")

c3, c4 = st.columns(2, gap="large")
with c3:
    ws = services.weather_summary(df)
    rare = ws[ws["hours"] < 50]
    st.subheader("Weather condition")
    note = "Spread of hourly volume per recorded condition, most frequent first."
    if len(rare):
        note += " Few hours: " + ", ".join(f"{w} ({n})" for w, n in zip(rare["weather_main"], rare["hours"])) + "."
    st.caption(note)
    ui.chart(charts.weather_box(df, ws["weather_main"].tolist()), alt="Box plot of traffic volume by weather condition",
             key="an_weather")
    st.markdown(f"**Insight.** {services.insight_weather(ws)}")
with c4:
    st.subheader("Temperature")
    st.caption("Scatter plot: one dot per hour, coloured by intensity class; the line is the mean in 2.5 °C steps.")
    ui.chart(charts.temperature_scatter(df, services.temperature_bins(df)),
             alt="Scatter plot of traffic volume against temperature", key="an_temp")
    st.markdown(f"**Insight.** {services.insight_temperature(df)}")

c5, c6 = st.columns(2, gap="large")
with c5:
    st.subheader("Intensity through the day")
    st.caption("Share of Low, Medium and High hours at each hour.")
    ui.chart(charts.intensity_by_hour(df), alt="Share of intensity classes by hour", key="an_int")
    st.markdown(f"**Insight.** {services.insight_intensity_hour(df)}")
with c6:
    st.subheader("Weekday against weekend")
    st.caption("Mean volume by hour; weekend dashed. Shading is the middle 50% of hours.")
    ui.chart(charts.hourly_lines(services.hourly_profile(df, "day_type")), alt="Weekday and weekend hourly profiles",
             key="an_daytype")
    st.markdown(f"**Insight.** {services.insight_daytype(df)}")

summary = services.day_type_summary(df).dropna(subset=["hours"])
st.dataframe(
    summary.rename(columns={"day_type": "Day type", "mean_volume": "Mean veh/h", "median_volume": "Median veh/h",
                            "peak_hour_mean": "Busiest hour, mean", "share_high": "High hours",
                            "hours": "Hours"}),
    hide_index=True, alt="Weekday and weekend summary statistics",
    column_config={"Mean veh/h": st.column_config.NumberColumn(format="%.0f"),
                   "Median veh/h": st.column_config.NumberColumn(format="%.0f"),
                   "Busiest hour, mean": st.column_config.NumberColumn(format="%.0f"),
                   "High hours": st.column_config.NumberColumn(format="percent"),
                   "Hours": st.column_config.NumberColumn(format="localized")})
