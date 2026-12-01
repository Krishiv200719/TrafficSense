"""Interactive prediction form for Jupyter / Google Colab (ipywidgets 7 or 8).

    from trafficsense.app import build_app
    build_app()            # loads models/trafficsense.joblib and displays the form

The form only collects inputs and turns them into one row in the raw dataset schema;
all preprocessing and prediction happen in trafficsense.predict.predict, i.e. inside the
saved pipelines, exactly as for the command line and the notebook.
"""
import datetime as dt
import html

import pandas as pd

from .features import KELVIN_OFFSET, MAX_PLAUSIBLE_RAIN_MM
from .intensity import INTENSITY_LABELS
from .predict import DEFAULT_MODEL_PATH, load_bundle, predict

# The holiday names that occur in the training data. Only "is it a holiday" reaches the model.
HOLIDAYS = ["Christmas Day", "Columbus Day", "Independence Day", "Labor Day", "Martin Luther King Jr Day",
            "Memorial Day", "New Years Day", "State Fair", "Thanksgiving Day", "Veterans Day",
            "Washingtons Birthday"]
NO_HOLIDAY = "No holiday"
INTENSITY_COLORS = {"Low": "#2e7d32", "Medium": "#ef6c00", "High": "#c62828"}


def make_record(date, hour, temp_c, weather, rain_mm, snow_mm, clouds_pct, holiday) -> dict:
    """One hour in the raw CSV schema (temperature in Kelvin, holiday name or None)."""
    if date is None:
        raise ValueError("please choose a date")
    if not 0 <= int(hour) <= 23:
        raise ValueError("hour must be between 0 and 23")
    return {
        "date_time": f"{date:%Y-%m-%d} {int(hour):02d}:00:00",
        "holiday": None if holiday in (None, "", NO_HOLIDAY) else holiday,
        "temp": round(float(temp_c) + KELVIN_OFFSET, 2),
        "rain_1h": float(rain_mm),
        "snow_1h": float(snow_mm),
        "clouds_all": int(clouds_pct),
        "weather_main": weather,
    }


def weather_options(bundle) -> list[str]:
    """Weather categories the saved model was trained on (read from its fitted encoder)."""
    enc = (bundle["regressor"].named_steps["preprocess"].named_steps["encode"]
           .named_transformers_["weather"].named_steps["onehot"])
    return [str(c) for c in enc.categories_[0] if c != "missing"]


def render_result_html(result: pd.Series, record: dict, bundle: dict) -> str:
    """HTML card for one prediction row returned by trafficsense.predict.predict."""
    e = html.escape
    label = str(result["predicted_intensity"])
    color = INTENSITY_COLORS.get(label, "#455a64")
    thr = bundle["thresholds"]
    when = pd.Timestamp(record["date_time"])
    bars = "".join(
        f"<div style='display:flex;align-items:center;gap:8px;margin:2px 0'>"
        f"<span style='width:62px'>{lab}</span>"
        f"<div style='flex:1;background:#eceff1;border-radius:4px;height:10px'>"
        f"<div style='width:{100 * float(result[f'p_{lab}']):.1f}%;background:{INTENSITY_COLORS[lab]};"
        f"height:10px;border-radius:4px'></div></div>"
        f"<span style='width:44px;text-align:right'>{100 * float(result[f'p_{lab}']):.0f}%</span></div>"
        for lab in INTENSITY_LABELS
    )
    rows = [
        ("Date", f"{when:%A %d %B %Y}"), ("Hour", f"{when:%H:00}"),
        ("Holiday", record["holiday"] or "none"), ("Weather", record["weather_main"]),
        ("Temperature", f"{record['temp'] - KELVIN_OFFSET:.1f} °C"), ("Rain", f"{record['rain_1h']:g} mm/h"),
        ("Snow", f"{record['snow_1h']:g} mm/h"), ("Cloud cover", f"{record['clouds_all']} %"),
    ]
    summary = "".join(f"<tr><td style='color:#607d8b;padding:1px 12px 1px 0'>{e(k)}</td><td>{e(str(v))}</td></tr>"
                      for k, v in rows)
    models = bundle["selected_models"]
    note = ""
    if result["intensity_from_volume"] != label:
        note = (f"<div style='margin-top:6px;color:#8d6e63;font-size:12px'>Near a class boundary: the predicted "
                f"volume alone would be <b>{e(str(result['intensity_from_volume']))}</b>.</div>")
    card = f"""
<div style="font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;border:1px solid #cfd8dc;
            border-radius:10px;padding:14px 16px;max-width:640px;color:#263238;background:#fff">
  <div style="display:flex;gap:28px;align-items:flex-end;flex-wrap:wrap">
    <div><div style="font-size:12px;color:#607d8b">Predicted traffic volume</div>
         <div style="font-size:30px;font-weight:700">{int(result['predicted_volume']):,}
           <span style="font-size:14px;font-weight:400;color:#607d8b">vehicles / hour</span></div></div>
    <div><div style="font-size:12px;color:#607d8b">Predicted intensity</div>
         <span style="display:inline-block;margin-top:4px;padding:4px 14px;border-radius:14px;color:#fff;
                      font-weight:600;background:{color}">{e(label)}</span></div>
  </div>
  {note}
  <div style="margin-top:12px;font-size:13px">{bars}</div>
  <div style="margin-top:8px;font-size:12px;color:#607d8b">Classes: Low &lt; {thr['lower']:,.0f} ≤ Medium &lt;
       {thr['upper']:,.0f} ≤ High vehicles/hour (training-period tertiles)</div>
  <div style="display:flex;gap:28px;margin-top:12px;flex-wrap:wrap;font-size:13px">
    <table>{summary}</table>
    <div><div style="color:#607d8b">Selected models</div>
         <div>Volume: <b>{e(models['regression'])}</b></div>
         <div>Intensity: <b>{e(models['classification'])}</b></div>
         <div style="color:#90a4ae;font-size:12px;margin-top:4px">chosen by time-series CV<br>
              trained {e(bundle['train_period'][0][:10])} → {e(bundle['train_period'][1][:10])}</div></div>
  </div>
</div>"""
    # ≤, °, → as character references: renders correctly whatever encoding the viewer assumes
    return card.encode("ascii", "xmlcharrefreplace").decode("ascii")


class PredictionApp:
    """The widget form. `app.widget` is what gets displayed; `app.run()` predicts the current inputs."""

    def __init__(self, bundle: dict):
        import ipywidgets as w

        self.bundle = bundle
        style, wide = {"description_width": "110px"}, w.Layout(width="320px")
        options = weather_options(bundle)
        self.date = w.DatePicker(description="Date", value=dt.date.today(), style=style, layout=wide)
        self.hour = w.Dropdown(description="Time", options=[(f"{h:02d}:00", h) for h in range(24)], value=8,
                               style=style, layout=wide)
        self.holiday = w.Dropdown(description="Holiday", options=[NO_HOLIDAY] + HOLIDAYS, value=NO_HOLIDAY,
                                  style=style, layout=wide)
        self.weather = w.Dropdown(description="Weather", options=options,
                                  value="Clouds" if "Clouds" in options else options[0], style=style, layout=wide)
        self.temp = w.FloatSlider(description="Temperature °C", value=10.0, min=-40, max=45, step=0.5,
                                  style=style, layout=wide)
        self.rain = w.FloatSlider(description="Rain mm/h", value=0.0, min=0, max=MAX_PLAUSIBLE_RAIN_MM, step=0.1,
                                  style=style, layout=wide)
        self.snow = w.FloatSlider(description="Snow mm/h", value=0.0, min=0, max=10, step=0.05,
                                  style=style, layout=wide)
        self.clouds = w.IntSlider(description="Cloud cover %", value=40, min=0, max=100, step=5,
                                  style=style, layout=wide)
        self.button = w.Button(description="Predict traffic", button_style="primary", icon="car",
                               layout=w.Layout(width="200px", margin="8px 0 8px 114px"))
        self.output = w.HTML()
        self.button.on_click(lambda _: self.run())
        title = w.HTML("<h3 style='margin:0 0 4px'>TrafficSense: hourly traffic on I-94 westbound</h3>"
                       "<div style='color:#607d8b;margin-bottom:8px'>Choose an hour and the weather, then press "
                       "<b>Predict traffic</b>.</div>")
        form = w.HBox([w.VBox([self.date, self.hour, self.holiday, self.weather]),
                       w.VBox([self.temp, self.rain, self.snow, self.clouds])])
        self.widget = w.VBox([title, form, self.button, self.output])

    def record(self) -> dict:
        return make_record(self.date.value, self.hour.value, self.temp.value, self.weather.value,
                           self.rain.value, self.snow.value, self.clouds.value, self.holiday.value)

    def run(self):
        """Predict the current inputs, show the card and return the prediction row (None on bad input)."""
        try:
            rec = self.record()
            result = predict([rec], self.bundle).iloc[0]
        except ValueError as err:
            self.output.value = f"<div style='color:#c62828'>⚠ {html.escape(str(err))}</div>"
            return None
        self.output.value = render_result_html(result, rec, self.bundle)
        return result

    def _ipython_display_(self):
        from IPython.display import display
        display(self.widget)


def build_app(bundle: dict | None = None, model_path=DEFAULT_MODEL_PATH, run: bool = True) -> PredictionApp:
    app = PredictionApp(bundle if bundle is not None else load_bundle(model_path))
    if run:
        app.run()  # show a first prediction straight away
    return app
