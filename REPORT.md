# TrafficSense: Predicting Hourly Traffic Volume and Intensity on Interstate 94

*Machine Learning Mini Project, Domain G (Transportation): Traffic prediction*

Team members: Krishiv SOlanki · Date: November 2026

---

## Abstract

We predict the hourly number of vehicles on westbound Interstate 94 between Minneapolis and St Paul, and classify each hour as Low, Medium or High traffic intensity. We use the public UCI *Metro Interstate Traffic Volume* dataset (48,204 hourly records, 2012–2018). After cleaning (removing 7,629 duplicate rows, fixing impossible weather readings and correcting the holiday labels) we engineered calendar and weather features. Four regressors and four classifiers were compared with time-series cross-validation, and the final models were tested on a held-out future year (Oct 2017 – Sep 2018). Gradient Boosting predicted volume with R² = 0.958 and a mean absolute error of 249 vehicles/h. Random Forest classified intensity with 90.9 % accuracy and 91.0 % recall on High-traffic hours. Time of day, day type and holidays dominate the predictions, and weather plays a minor role.

## 1. Introduction

Congestion wastes time and fuel and increases emissions and accident risk. Many congestion problems are predictable: commuters travel at the same hours every working day. If authorities know in advance which hours will be heavy, they can schedule road works, adjust signal timings, place incident-response crews and warn drivers.

## 2. Problem Statement

Given the date and hour, the holiday calendar and the weather, predict for one road segment:

1. the **traffic volume** (vehicles per hour), a regression problem, and
2. the **traffic intensity class** (Low / Medium / High), a classification problem.

**Beneficiaries:** traffic-management centres, city planners, logistics companies, navigation services and commuters.

**Why ML:** traffic depends on interactions (rush hours exist only on workdays, holidays behave like weekends, snow matters more at rush hour). These are hard to capture with hand-written rules but are learned well by tree-based models from historical data.

## 3. Objectives

* Clean and understand six years of hourly traffic and weather data.
* Explore the drivers of traffic through at least five visualizations.
* Engineer suitable features without leaking future information.
* Train, compare and select among at least three algorithms per task.
* Evaluate with appropriate metrics on a held-out future period and interpret the results.
* Save a reusable model that predicts from raw inputs.

## 4. Literature Review

Short-term traffic forecasting has a long history. Classical time-series methods (ARIMA-type models) work well when recent counts are available. Machine-learning approaches such as random forests and gradient-boosted trees are widely used because they capture non-linear calendar and weather effects without manual feature interactions. Deep-learning models (LSTMs, graph neural networks) dominate network-wide forecasting with many sensors. Two points from the forecasting literature guide this project: models must be validated on **later** data than they were trained on, and cross-validation must respect time order (Hyndman & Athanasopoulos, 2021). We follow both. Random Forest (Breiman, 2001) and Gradient Boosting (Friedman, 2001) are the main non-linear methods compared.

## 5. Dataset Description

| Item | Value |
|---|---|
| Name | Metro Interstate Traffic Volume |
| Source | UCI Machine Learning Repository #492 (Hogue, 2019), DOI 10.24432/C5X60B. Counts from MnDOT ATR station 301, weather from OpenWeatherMap |
| Rows / columns | 48,204 / 9 (40,575 rows after cleaning) |
| Period | 2012-10-02 to 2018-09-30, hourly |
| Target | `traffic_volume` (int, 0 – 7,280 vehicles/h) |

| Feature | Type | Description |
|---|---|---|
| `holiday` | text | holiday name, blank otherwise (11 distinct values) |
| `temp` | float | temperature, Kelvin |
| `rain_1h`, `snow_1h` | float | mm of rain / snow in the hour |
| `clouds_all` | int | cloud cover % |
| `weather_main` | text | 11 categories (Clear, Clouds, Rain, Snow, Mist, …) |
| `weather_description` | text | 38 finer categories |
| `date_time` | datetime | local hour |

**Missing values:** only `holiday` has blanks (48,143), and a blank means "not a holiday".

**Limitations:** one sensor and one direction; a 10-month gap (Aug 2014 – Jun 2015) and other missing hours; no data on incidents, road works or events; impossible weather readings; holidays flagged only at midnight.

## 6. Data Preprocessing

| Step | What | Why |
|---|---|---|
| Duplicates | 17 exact duplicates removed; 7,612 extra rows for 5,430 already-present hours (one per co-occurring weather condition) removed, keeping the first-listed record | the target is identical in every repeated hour (verified, and enforced in code), so keeping them over-weights those hours. Keeping the most road-relevant condition instead changes 5.4 % of weather labels but moves time-series CV by far less than the fold-to-fold noise (RMSE ±1 vs ±71), so the original strategy was kept |
| Incorrect data | 10 temperatures of 0 K and one rain value of 9,831 mm/h set to missing | physically impossible. A fixed physical rule is used rather than a data percentile, so no test information is used |
| Missing values | median imputation (numeric), "missing" category (weather), both fitted on training data only | keeps all rows; median is robust to skew |
| Holiday labels | spread from the 00:00 row to all 24 hours of the date (53 → 1,203 holiday hours) | otherwise holiday rush hours look like normal workdays |
| Outliers in target | kept | low volumes (night, storms) are real |
| Encoding | one-hot for hour (24), weekday (7), month (12) and weather (11), unknown categories ignored | no false ordering between categories |
| Scaling | standardisation of numeric features for Linear/Logistic Regression only | helps optimisation and comparability of coefficients. Trees do not need it |
| Feature selection | dropped `weather_description` (redundant), raw timestamp (replaced by parts), year (would force extrapolation) | see EDA |
| Train-test split | **chronological**: train Oct 2012 – Sep 2017 (31,842 h, 78 %), test Oct 2017 – Sep 2018 (8,733 h, 22 %) | a random split would let the model see neighbouring hours of the test period. A full test year covers every season and holiday |

All row-level transformations are implemented once (`trafficsense/features.py`) and embedded as the first step of every saved model pipeline. Training and prediction therefore apply identical preprocessing.

## 7. Exploratory Data Analysis

All EDA uses the training period only. The figures are in `reports/figures/`.

1. **Histogram of volume** (`01`): multi-modal, with a night peak at ~300–1,000, a hump at ~2,800 and a daytime mass at ~4,500–6,000. The mean (≈3,280) is not a typical hour.
2. **Hourly profile by day type** (`02`): workdays peak at ~6,200 (07:00) and ~6,300 (16:00). Weekends and holidays have no morning peak and a flat midday plateau of ~4,300. The hour × day-type interaction is the key pattern.
3. **Weekday × hour heatmap** (`03`): Mon–Fri are nearly identical. Sunday is the quietest day (≈2,400 vs ≈3,600 mean on Tue–Fri). Nights after Friday and Saturday are busier.
4. **Box plot by weather** (`04`): heavy overlap, so weather is weak. Fog and mist look low partly because they occur mostly at night (67 % and 55 % of their hours).
5. **Monthly bar chart** (`05`): mild seasonality. Dec/Jan are about 10 % below summer.
6. **Temperature scatter** (`06`): no clear relationship once the hour is ignored.
7. **Correlation heatmap** (`07`): hour 0.35, workday 0.23, weekend −0.21. Rain and snow are near 0.
8. **Timeline** (`08`): stable level over six years (train mean 3,282 vs test mean 3,323) and the 10-month gap is visible.
9. **Class balance** (`09`): the training tertiles also give ≈33/33/35 % classes in the unseen test year.

## 8. Methodology

* **Intensity thresholds:** the 1st and 2nd tertiles of training volume, **2,255** and **4,584** vehicles/h (Low < 2,255 ≤ Medium < 4,584 ≤ High). Inside cross-validation they are recomputed from each fold's training part.
* **Model selection:** 5-fold expanding-window time-series cross-validation on the training period. The lowest mean CV RMSE wins for regression, and the highest mean CV macro-F1 for classification. The test year is not used for any decision.
* **Final evaluation:** the selected models are refitted on the full training period and scored once on the test year.

## 9. Algorithms Used

| Regression | Classification | Notes |
|---|---|---|
| Linear Regression | Logistic Regression | linear baseline (scaled inputs) |
| Decision Tree (depth 12, ≥5 per leaf) | Decision Tree (same) | interpretable rules; limited depth against overfitting |
| Random Forest (150 trees) | Random Forest (150 trees) | bagging of decorrelated trees |
| Gradient Boosting (histogram-based) | Gradient Boosting | sequential trees correcting residuals |

## 10. Model Training

Implemented with scikit-learn 1.9.1 `Pipeline`s (feature builder → imputer/encoder/scaler → model), random seed 42. Total training and CV time is about 30 s on a laptop.

## 11. Model Evaluation and 12. Model Comparison

**Regression: test year** (CV = time-series CV on the training period)

| Model | CV RMSE | Train RMSE | MAE | MSE | RMSE | R² |
|---|---|---|---|---|---|---|
| Linear Regression | 792 ± 21 | 786 | 572.0 | 599,640 | 774.4 | 0.847 |
| Decision Tree | 653 ± 42 | 642 | 444.2 | 413,333 | 642.9 | 0.894 |
| Random Forest | 453 ± 73 | 233 | **245.7** | 169,087 | 411.2 | 0.957 |
| **Gradient Boosting** | **438 ± 71** | 387 | 249.2 | **163,979** | **404.9** | **0.958** |

**Classification: test year** (macro averages)

| Model | CV F1 | Accuracy | Precision | Recall | F1 | Recall (High) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.871 | 0.881 | 0.882 | 0.881 | 0.882 | 0.885 |
| Decision Tree | 0.857 | 0.857 | 0.857 | 0.857 | 0.856 | 0.896 |
| **Random Forest** | **0.896** | **0.909** | **0.909** | **0.909** | **0.909** | **0.910** |
| Gradient Boosting | 0.888 | 0.906 | 0.906 | 0.906 | 0.906 | 0.907 |

**Confusion matrix, Random Forest, test year** (rows = true class)

| | pred Low | pred Medium | pred High |
|---|---|---|---|
| true Low | 2,707 | 124 | 13 |
| true Medium | 131 | 2,470 | 257 |
| true High | 3 | 271 | 2,757 |

**Most important metric.** For regression it is RMSE, because large misses (unexpected congestion) are the costly ones and RMSE penalises them most. For classification, macro-F1 is used for selection and **High-class recall** is the key operational figure: a missed High hour (no staff, no warning, road works at the wrong time) costs more than a false alarm. Accuracy is meaningful here only because the classes are balanced by construction.

## 13. Results and Discussion

* **Best models:** Gradient Boosting for volume (lowest CV RMSE, smallest train/CV gap of the strong models) and Random Forest for intensity (highest CV macro-F1). Random Forest has a marginally better test MAE for regression, but selection followed the pre-declared CV rule.
* **Over/underfitting:** linear models underfit (train ≈ CV error, both high). Random Forest regression overfits the training hours (train RMSE 233 vs CV 453) but still generalises well thanks to averaging.
* **Error structure:** 88 % of test hours are predicted within ±500 vehicles. Errors are largest at rush hours (peak MAE at 16:00) and are asymmetric: 32 hours had traffic >2,000 below the prediction vs 10 above, which is typical of unannounced disruptions. Classification errors are almost always between adjacent classes (only 16 of 5,875 Low/High hours were confused with the opposite extreme).
* **Most important feature:** the timestamp (hour + weekday + month). Shuffling it raises RMSE from ≈405 to ≈2,700. The holiday flag comes next, and weather contributes little.
* **Interactive use:** an ipywidgets form in the notebook (also in Google Colab) takes date, hour, weather and holiday, and shows the predicted volume, intensity, probabilities and the selected models, using the same saved pipelines.
* **Prediction:** the saved bundle reproduces the test predictions exactly when reloaded in a new process and gives sensible answers for new hours (Tue 08:00 → 5,783 High, Sun 03:00 → 388 Low, Christmas 17:00 → 2,745 Medium).

## 14. Conclusion

Hourly traffic on this road is highly predictable from the calendar. Tree ensembles reach R² ≈ 0.96 for volume and ≈ 91 % accuracy for intensity on a fully unseen future year, far ahead of the linear baselines, because traffic is driven by interactions between hour and type of day.

## 15. Limitations

* One road and direction; not validated elsewhere.
* No incident, event, road-work or school-calendar data, which causes the largest errors.
* Uses observed weather, while real deployment would use forecasts.
* Intensity classes are relative tertiles, not engineering capacity levels.
* Data gaps reduce the training history.

## 16. Future Scope

* Lag and rolling features for next-hour forecasting when live counts exist.
* Event and incident feeds, school holidays.
* Train on weather forecasts; prediction intervals via quantile regression.
* Hyper-parameter search with time-series CV.
* A small API or dashboard for traffic operators.

## 17. References

1. Hogue, J. (2019). *Metro Interstate Traffic Volume* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B
2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
3. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
4. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts.
5. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
