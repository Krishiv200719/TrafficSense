# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
Primarily an audience in a room watching the Streamlit app projected or screen-shared during a project presentation: instructors and examiners judging an ML mini project, with the presenter driving. Legibility at distance and on a washed-out projector matters more than density. Secondary: the same people later clicking through on a laptop.

## Product Purpose
TrafficSense predicts hourly traffic volume (vehicles per hour, regression) and a Low / Medium / High traffic-intensity class (classification) for westbound I-94 between Minneapolis and St Paul, from the date, hour, weather and holiday status. The app is a frontend over an existing scikit-learn project: it presents the dataset, the model comparison and live predictions from the saved models. Success: an audience understands within seconds what is being predicted, how good the models are, and sees a live prediction respond to inputs.

## Positioning
Built on six years of real hourly counts from one Minnesota DoT station (UCI dataset 492) with a strict chronological split: models are selected by time-series cross-validation on 2012–2017 and judged once on the unseen year Oct 2017 – Sep 2018. Every number on screen is reproducible from the saved artifacts.

## Operating Context
Presented live from a laptop to a projector; the presenter navigates pages, changes prediction inputs and points at charts. Run locally with `streamlit run app/streamlit_app.py`. Also reviewed alongside a Jupyter notebook and a written report.

## Capabilities and Constraints
- Streamlit + Plotly frontend only; no training in the app. Reuses `trafficsense` package, `models/trafficsense.joblib`, `reports/`.
- Pages: Overview, Traffic prediction, Traffic analytics, Model performance, About.
- Inputs: date, hour, temperature (°C, converted to Kelvin), weather category from the model's encoder, rain, snow, cloud cover, holiday.
- The data measures traffic volume at one counting station, not congestion or road capacity; Low/Medium/High are categories derived from volume (training-period tertiles 2,255 and 4,584 veh/h).
- Selection logic: lowest CV RMSE (Gradient Boosting) and highest CV macro-F1 (Random Forest); never chosen on test results.

## Evidence on Hand
Real dataset (data/raw), comparison CSVs and summary.json (reports/), 14 notebook figures. No users, testimonials or deployment exist; none may be invented. No synthetic data or fabricated metrics anywhere.

## Product Principles
- Every figure is real and traceable to the saved artifacts.
- Volume is not congestion; say so wherever intensity appears.
- Cross-validation and test-year results are always distinguished.
- Readable from the back of a room.
