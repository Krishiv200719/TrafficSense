# TrafficSense

Predicts hourly traffic **volume** (regression) and traffic **intensity** (Low / Medium / High, classification) on westbound I-94, Minneapolis–St Paul. It uses the UCI *Metro Interstate Traffic Volume* dataset (48,204 hourly rows, Oct 2012 – Sep 2018).

| Task | Best model (chosen by time-series CV) | Test year Oct 2017 – Sep 2018 |
|---|---|---|
| Volume | Gradient Boosting | MAE 249 · RMSE 405 · R² 0.958 |
| Intensity | Random Forest | Accuracy 0.909 · macro-F1 0.909 · High recall 0.910 |

## Layout

```
data/raw/                     Metro_Interstate_Traffic_Volume.csv.gz (UCI #492)
notebooks/TrafficSense.ipynb  full workflow with outputs, 14 figures, explanations, interactive form
                              (runs locally and in Google Colab)
trafficsense/                 shared code used by the notebook, CLI and tests
  data.py        load, dataset-level cleaning, chronological split
  features.py    row-level feature engineering (runs inside every saved pipeline)
  intensity.py   Low/Medium/High thresholds from training tertiles
  modeling.py    sklearn pipelines for 4 regressors + 4 classifiers
  evaluation.py  MAE/MSE/RMSE/R², accuracy/precision/recall/F1, confusion matrix
  training.py    CV comparison, selection, saving   (python -m trafficsense.training)
  predict.py     load model + predict from raw rows  (python -m trafficsense.predict)
  app.py         ipywidgets prediction form for Jupyter / Colab
app/                          Streamlit web app (frontend only; loads the saved model and reports)
  streamlit_app.py  entry point: page config, navigation, sidebar, error handling
  app_pages/        one script per page: overview, prediction, analytics, models, about
  services.py       data loading, validation, prediction calls (no Streamlit code)
  cache.py          st.cache_resource / st.cache_data wrappers
  charts.py         Plotly figures (timetable-poster style)
  ui.py             small shared helpers and the few CSS rules the theme cannot express
  static/fonts/     self-hosted Archivo and Archivo Narrow
app/.streamlit/config.toml    app theme (light, built for projectors), port 8505 and static file serving
PRODUCT.md                    product context used for the app's design
models/trafficsense.joblib    both best models + thresholds + metadata
reports/                      comparison CSVs, summary.json, figures/
tests/                        pytest suite (leakage, split, metrics, model I/O, notebook)
REPORT.md                     project report
pyproject.toml                makes `trafficsense` installable (pip install -e .)
requirements.txt              exact versions for a local environment
requirements-colab.txt        what the notebook installs in Colab (scikit-learn pinned to the model's version)
scripts/make_colab_zip.py     builds dist/TrafficSense_colab.zip for Colab (no .venv, caches, __MACOSX)
```

## Run

```bash
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r requirements.txt -e .
```

The `-e .` installs the `trafficsense` package into the environment. The saved model refers to it, so without that step the model loads only from the project folder.

```bash
.venv/bin/python -m trafficsense.training
```

```bash
.venv/bin/python -m trafficsense.predict --example
```

```bash
.venv/bin/python -m pytest
```

To use the CLI with your own data, `--input` takes a CSV with the columns `date_time, holiday, temp (Kelvin), rain_1h, snow_1h, clouds_all, weather_main`, the same format as the raw dataset. Put the holiday name on **every** hour of a holiday (the raw CSV marks only the midnight row; the training code spreads it to the whole day, but the CLI predicts row by row) and leave it empty on normal days.

## Google Colab

1. On your computer, build the upload bundle (14.6 MB: code, dataset, saved model, notebook, without `.venv`, caches or macOS `__MACOSX`/`._*` files):

   ```bash
   .venv/bin/python scripts/make_colab_zip.py
   ```

2. In Colab, choose *File → Upload notebook* and pick `notebooks/TrafficSense.ipynb`.
3. Choose *Runtime → Run all*. When the setup cell asks, upload `dist/TrafficSense_colab.zip`. Alternatively, put the zip, or the unzipped `TrafficSense` folder, in `/content` or in Google Drive *MyDrive* beforehand.

The setup cell unpacks the project (skipping macOS metadata), installs `requirements-colab.txt` and makes the package importable. If Colab had to upgrade a package that was already loaded, it restarts the runtime once; then choose *Run all* again. If the dataset is missing, it downloads it from UCI.

## Interactive prediction

In the notebook (section *Interactive prediction*), or in any Jupyter session with the package installed:

```python
from trafficsense.app import build_app
build_app()
```

Enter the date, the hour, the temperature (°C), the weather, rain, snow, cloud cover and holiday. The card shows the predicted volume, the intensity class with its probabilities, the selected models and an input summary. The form only builds a raw-format row; all preprocessing happens inside the saved pipelines, via the same `predict()` as the CLI.

## Streamlit web app

A dashboard on top of the existing project. It does not train anything: it loads `models/trafficsense.joblib`, the cleaned dataset (cleaned by `trafficsense.data.clean_dataset`, as in training) and the evaluation files in `reports/`, and every prediction goes through `trafficsense.predict.predict`, so preprocessing happens only inside the saved pipelines.

Install the environment as described under **Run** above; `requirements.txt` includes `streamlit` and `plotly`. If you installed the package another way, add them with `pip install -e ".[web]"`. Then, from the project root:

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

The app opens at http://localhost:8505. Its theme lives in `app/.streamlit/config.toml`, next to the app script, so it applies whichever folder you start it from.

The look is a light "timetable poster" built to read on a projector: warm white paper, black ink, a timetable-yellow navigation rail, condensed numerals, and intensity always written out as well as coloured (Low grey, Medium ochre, High red). Its signature is the day drawn as a timetable, one row per hour.

Pages:

| Page | Contents | Controls |
|---|---|---|
| Overview | dataset size, selected models, test-year error and accuracy; a typical day as an hour-by-hour timetable; volume distribution with the three classes; class shares in training and test years; weekday against weekend | Weekday / Weekend switch |
| Predict an hour | predicted volume and intensity at poster size, classifier probabilities, the whole day predicted hour by hour with the chosen hour highlighted, the day against observed history, the raw row sent to the model and the models used | date, time, weather, holiday, temperature (°C), rain, snow, cloud cover, **Predict traffic** |
| Traffic analytics | every chart type the project brief lists: line charts (by hour, by month, weekday against weekend), bar chart (by weekday), heatmap (weekday × hour), correlation heatmap, pair plot, count plot (hours per weather condition by class), box plot (weather), scatter plot (temperature); intensity by hour. Each chart is followed by an insight sentence computed from the selected data | years, day type, exclude holidays |
| Model performance | cross-validation and test-year scores side by side for all eight models (MAE, MSE, RMSE, R²; accuracy, precision, recall, F1, High recall), the selected one highlighted (chosen with `trafficsense.training.select_best`), metric definitions and which metric matters most, a test week of actual against predicted, predicted-against-actual scatter and error distribution for the whole test year, permutation importance (same method and sample as the notebook), the confusion matrix. Re-scores the saved models and warns if that does not reproduce `reports/summary.json` | Volume / Intensity switch, week picker |
| About | problem, dataset, workflow, models, technology, limitations; states that the data measures volume, not congestion | – |

Inputs outside the allowed ranges cannot be entered (Streamlit keeps the last valid value) and are checked again before prediction; unusual but valid combinations (rain with "Clear", snow at 20 °C, a holiday in the wrong month) show a warning.

Tests: `tests/test_streamlit_app.py` checks that the app's numbers match the saved artifacts, that a form prediction equals `trafficsense.predict` for the same row, the input validation, that every page renders without errors, and that every control does its job: each prediction input reaches the model, nothing predicts before the button, and each switch and filter changes what is shown (Streamlit's `AppTest`).

## Duplicate timestamps

5,430 of the 40,575 hours appear 2–6 times in the raw file (7,612 extra rows), once per co-occurring weather condition. `traffic_volume` is identical in all of them, and `clean_dataset` refuses to run if that ever stops being true. One row per hour is kept: the first-listed record, which is the API's primary condition. An order-independent alternative (keep the most road-relevant condition) changes the weather label of 5.4 % of hours but moves time-series CV RMSE by about 1 vehicle/h (fold spread ±71) and macro-F1 by 0.0003 (±0.03). The original strategy, and therefore all results, were kept. Details and the reproducible comparison are in the notebook.

## Design notes

* **No leakage.** The split is by time (train < 2017-10-01 ≤ test). All EDA that informs a decision uses only the training period. Imputation medians, scaling and the intensity thresholds are fitted on training rows only (and re-derived per CV fold). Model selection uses CV inside the training period, and the test year is scored once.
* **Consistent preprocessing.** `build_features` is the first step of every saved pipeline, so prediction takes raw rows and applies exactly the training transformations.
* The saved file needs the `trafficsense` package installed (`-e .` above), because the pipeline references `build_features`, and scikit-learn 1.9.1. A version mismatch triggers a warning.
