"""Streamlit-cached wrappers around services.py (models as resources, data as cached data)."""
import streamlit as st

import services


@st.cache_resource(show_spinner="Loading the saved models…")
def model() -> dict:
    return services.load_model()


@st.cache_data(show_spinner=False)
def results() -> services.ModelResults:
    return services.load_results()


@st.cache_data(show_spinner="Loading and cleaning the dataset…")
def dataset(lower: float, upper: float) -> services.Dataset:
    return services.load_dataset({"lower": lower, "upper": upper})


@st.cache_data(show_spinner="Scoring the saved models on the test year…")
def test_evaluation(lower: float, upper: float) -> services.TestEvaluation:
    return services.evaluate_on_test(model(), dataset(lower, upper))


def thresholds() -> tuple[float, float]:
    """Training-period intensity thresholds as stored in reports/summary.json."""
    t = results().summary["thresholds"]
    return float(t["lower"]), float(t["upper"])


@st.cache_data(show_spinner="Measuring feature importance on the test year…")
def importance(lower: float, upper: float):
    return services.permutation_importance_test(model(), dataset(lower, upper))
