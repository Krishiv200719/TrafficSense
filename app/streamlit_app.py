"""TrafficSense web app. From the project root:

    streamlit run app/streamlit_app.py

A frontend only: it loads models/trafficsense.joblib and reports/ produced by
trafficsense.training and the notebook, and never trains anything.
"""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for p in (str(APP_DIR), str(ROOT)):  # works with or without `pip install -e .`
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st  # noqa: E402

st.set_page_config(page_title="TrafficSense", page_icon=":material/traffic:", layout="wide",
                   initial_sidebar_state="auto")

import cache  # noqa: E402
import services  # noqa: E402
from ui import inject_css  # noqa: E402

inject_css()

PAGES = APP_DIR / "app_pages"
nav = st.navigation({
    "TrafficSense · I-94 westbound": [
        st.Page(PAGES / "overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page(PAGES / "prediction.py", title="Predict an hour", icon=":material/schedule:", url_path="predict"),
        st.Page(PAGES / "analytics.py", title="Traffic analytics", icon=":material/insights:", url_path="analytics"),
        st.Page(PAGES / "models.py", title="Model performance", icon=":material/leaderboard:", url_path="models"),
        st.Page(PAGES / "about.py", title="About", icon=":material/info:", url_path="about"),
    ]
})

with st.sidebar:
    try:
        bundle = cache.model()
        st.caption(f"Saved model: models/trafficsense.joblib  \nscikit-learn {bundle.get('sklearn_version')}  \n"
                   f"Trained on {bundle['train_period'][0][:10]} to {bundle['train_period'][1][:10]}")
    except services.ModelUnavailable as err:
        st.caption(f"Model not loaded: {err}")

try:
    nav.run()
except services.ModelUnavailable as err:
    st.error(str(err), title="The saved model could not be loaded", icon=":material/error:")
except FileNotFoundError as err:
    st.error(f"{err}\n\nRun `python -m trafficsense.training` from the project root to regenerate models/ and "
             "reports/.", title="A required project file is missing", icon=":material/error:")
