import datetime as dt

import pandas as pd
import streamlit as st

import cache
import charts
import services
import ui
from trafficsense.intensity import IntensityThresholds

res = cache.results()
lower, upper = cache.thresholds()
thr = IntensityThresholds(lower, upper)

st.title("Model performance")
st.markdown("Four regressors and four classifiers, compared two ways: **cross-validation** on the training years "
            "picks the model, and the **test year** judges it once afterwards. The test year never influences the "
            "choice.")

task = st.segmented_control("Task", ["Volume (regression)", "Intensity (classification)"],
                            default="Volume (regression)", required=True, key="mp_task")


@st.cache_data(show_spinner=False)
def _check(lower: float, upper: float) -> bool:
    ev = cache.test_evaluation(lower, upper)
    rep = cache.results().summary["test_metrics"]
    return (abs(ev.regression["RMSE"] - rep["regression"]["RMSE"]) < 1e-6
            and abs(ev.classification["F1"] - rep["classification"]["F1"]) < 1e-9)


def evaluation():
    try:
        ev = cache.test_evaluation(lower, upper)
    except services.ModelUnavailable as err:
        st.warning(str(err), title="Test-year charts need the saved model", icon=":material/warning:")
        return None
    if not _check(lower, upper):
        st.warning("Re-scoring the saved model does not reproduce reports/summary.json; the model file and reports "
                   "come from different training runs. Re-run python -m trafficsense.training.",
                   title="Saved model and reports disagree", icon=":material/sync_problem:")
    return ev


def table(df: pd.DataFrame, selected: str, key: str, cols: dict, fmt: dict, alt: str):
    out = pd.DataFrame({"Model": df.index, "Selected": ["Selected" if n == selected else "" for n in df.index]})
    for src, name in cols.items():
        out[name] = df[src].to_numpy()
    st.dataframe(out, hide_index=True, key=key, alt=alt,
                 column_config={"Selected": st.column_config.TextColumn(width="small")}
                 | {c: st.column_config.NumberColumn(format=f) for c, f in fmt.items()})


st.caption("Cross-validation: 5 expanding time-series folds inside Oct 2012 – Sep 2017; each fold trains on earlier "
           "hours and validates on the next block (class thresholds re-derived inside every fold). Test year: "
           f"Oct 2017 – Sep 2018, {res.summary['rows_test']:,} hours.")

if task.startswith("Volume"):
    sel = res.selected["regression"]
    st.subheader(f"{sel} has the lowest cross-validated error")
    st.caption("Outlined bars: cross-validation mean with ± one standard deviation (the selected model in yellow). "
               "Black bars: the test year.")
    ui.chart(charts.model_scores(res.regression, "CV_RMSE_mean", "CV_RMSE_std", "RMSE", sel, "RMSE"),
             alt="Regression models: cross-validated and test-year RMSE", key="mp_reg_chart")
    table(res.regression, sel, "mp_reg_table",
          {"CV_RMSE_mean": "CV RMSE", "CV_RMSE_std": "CV RMSE sd", "MAE": "Test MAE", "MSE": "Test MSE",
           "RMSE": "Test RMSE", "R2": "Test R²"},
          {"CV RMSE": "%.1f", "CV RMSE sd": "%.1f", "Test MAE": "%.1f", "Test MSE": "localized", "Test RMSE": "%.1f",
           "Test R²": "%.3f"},
          alt="Regression model comparison table")
    ui.definitions([
        ("MAE", "mean absolute error, the average size of a miss in vehicles per hour."),
        ("MSE", "mean squared error, the average squared miss (vehicles per hour, squared); RMSE is its square "
                "root, back in vehicles per hour."),
        ("RMSE", "root mean squared error; like MAE but large misses count more. Used to pick the regressor."),
        ("R²", "share of the variation in hourly volume the model explains; 1 is perfect, 0 is no better than "
               "always predicting the average."),
    ])
    st.markdown("**Which metric matters most here, and why.** RMSE, which was used for selection. A badly "
                "missed rush hour (predicting 3,000 when 6,000 arrive) matters far more for planning than many "
                "small misses at night, and RMSE punishes large errors more than MAE does. MAE is shown alongside "
                "because it is easier to read: the typical miss in vehicles per hour.")

    ev = evaluation()
    if ev is not None:
        st.subheader("A test week, actual against predicted")
        f = ev.frame
        first = f["date_time"].min().date()
        last = (f["date_time"].max() - pd.Timedelta(days=6)).date()
        start = st.date_input("Week starting", value=dt.date(2018, 3, 5), min_value=first, max_value=last,
                              key="mp_week", format="YYYY-MM-DD", width=240)
        wk = f[(f["date_time"] >= pd.Timestamp(start)) & (f["date_time"] < pd.Timestamp(start) + pd.Timedelta(days=7))]
        if wk.empty:
            st.info("No recorded hours in that week.", icon=":material/info:")
        else:
            err = (wk["predicted"] - wk["actual"]).abs().mean()
            st.caption(f"{start:%d %b} – {(pd.Timestamp(start) + pd.Timedelta(days=6)):%d %b %Y}: {len(wk)} hours, "
                       f"mean absolute error {err:,.0f} vehicles per hour.")
            ui.chart(charts.actual_vs_predicted(wk, thr), alt="Actual and predicted volume for one test week",
                     key="mp_week_chart")

        st.subheader("Every test-year hour")
        f = ev.frame
        resid = f["predicted"] - f["actual"]
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown("**Predicted against actual**")
            st.caption(f"{len(f):,} test-year hours; dots on the dashed line are perfect predictions.")
            ui.chart(charts.predicted_vs_actual(f), alt="Scatter of predicted against actual volume, test year",
                     key="mp_pva")
        with b:
            st.markdown("**Distribution of errors**")
            st.caption("Predicted minus actual; above zero means the model over-predicted.")
            ui.chart(charts.residual_histogram(f), alt="Histogram of prediction errors, test year", key="mp_resid")
        within = (resid.abs() <= 500).mean()
        big = f.loc[resid.abs() > 1500]
        st.markdown(f"**Insight.** {within:.0%} of test hours are predicted within 500 vehicles; the median error is "
                    f"{resid.median():+,.0f}, so there is no strong bias. The {len(big)} misses above 1,500 are "
                    f"{(big['predicted'] > big['actual']).mean():.0%} over-predictions: hours that turned out quieter "
                    "than their date, time and weather suggested.")

        st.subheader(f"What the {sel} regressor relies on")
        st.caption("Permutation importance on 3,000 test-year hours (as in the notebook): how much RMSE rises when "
                   "one input column is shuffled. Larger means the model depends on it more.")
        imp = cache.importance(lower, upper)
        ui.chart(charts.importance_bars(imp), alt="Permutation importance of each input column", key="mp_imp")
        st.markdown(f"**Insight.** `date_time` (which carries hour, weekday and month) dominates at "
                    f"+{imp['date_time']:,.0f} vehicles per hour; `holiday` is next at +{imp['holiday']:,.0f}. Weather "
                    f"columns add little (temperature +{imp['temp']:,.0f}, weather type +{imp['weather_main']:,.0f}).")
else:
    sel = res.selected["classification"]
    st.subheader(f"{sel} has the highest cross-validated F1")
    st.caption("Outlined bars: cross-validation macro-F1 mean ± one standard deviation (the selected model in "
               "yellow). Black bars: the test year.")
    ui.chart(charts.model_scores(res.classification, "CV_F1_mean", "CV_F1_std", "F1", sel, "Macro F1", fmt=".3f",
                                 lower_is_better=False),
             alt="Classification models: cross-validated and test-year macro F1", key="mp_cls_chart")
    fmt3 = "%.3f"
    table(res.classification, sel, "mp_cls_table",
          {"CV_F1_mean": "CV F1", "CV_F1_std": "CV F1 sd", "Accuracy": "Test accuracy",
           "Precision": "Test precision", "Recall": "Test recall", "F1": "Test F1", "Recall_High": "Test High recall"},
          {c: fmt3 for c in ["CV F1", "CV F1 sd", "Test accuracy", "Test precision", "Test recall", "Test F1",
                             "Test High recall"]},
          alt="Classification model comparison table")
    ui.definitions([
        ("Accuracy", "share of test hours given the right class."),
        ("Precision", "of the hours predicted as a class, the share that really were (averaged over classes)."),
        ("Recall", "of the hours that really were a class, the share found (averaged over classes)."),
        ("F1-score", "balance of precision and recall, averaged over the three classes. Used to pick the "
                     "classifier."),
    ])
    best = res.classification.loc[sel]
    st.markdown(f"**Which metric matters most here, and why.** Recall for the High class. Missing a busy hour "
                f"(calling it Low or Medium) is the costly mistake for anyone planning around traffic, more than a "
                f"false alarm, so High recall is reported on its own: {best['Recall_High']:.1%} for {sel}. Macro F1 "
                "was used to choose the model because the three classes are equally sized and all three matter.")

    ev = evaluation()
    if ev is not None:
        st.subheader("Where the classifier goes wrong")
        a, b = st.columns([1, 1], gap="large")
        with a:
            ui.chart(charts.confusion_heatmap(ev.confusion), alt="Confusion matrix of the selected classifier",
                     key="mp_cm")
        with b:
            cm = ev.confusion.to_numpy()
            far = int(cm[0, 2] + cm[2, 0])
            st.markdown(f"Almost every mistake is between neighbouring classes: Low and High are confused in "
                        f"**{far} of {int(cm.sum()):,}** test hours. Errors mostly fall on hours near a threshold.")
            ui.facts([("Class thresholds", f"Low < {lower:,.0f} ≤ Medium < {upper:,.0f} ≤ High"),
                      ("Derived from", "1/3 and 2/3 quantiles of training-year volume"),
                      ("Rows", "actual class; each row sums to 100%")],
                     alt="How the intensity classes are defined")
