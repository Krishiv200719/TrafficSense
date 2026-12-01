"""Small shared UI helpers. Styling lives in .streamlit/config.toml; the CSS below only does what the
theme cannot: poster-size numbers in keyed containers and tabular numerals."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import charts

CSS = """
<style>
[data-testid="stAppViewContainer"] .block-container { max-width: 1400px; padding-top: 2.4rem; }
::selection { background: #FFD400; color: #16150F; }
[data-testid="stMetricValue"], [data-testid="stTable"], [data-testid="stDataFrame"] { font-variant-numeric: tabular-nums; }
/* poster-scale numbers: only inside containers created with key="poster..." */
[class*="st-key-poster"] [data-testid="stMetricValue"] {
  font-family: "Archivo Narrow", Archivo, sans-serif; font-weight: 700; font-size: 4.6rem; line-height: 1;
  letter-spacing: -0.02em; }
[class*="st-key-poster"] [data-testid="stMetricLabel"] p { font-size: 1rem; }
[class*="st-key-poster_intensity_high"] [data-testid="stMetricValue"] { color: #D7261E; }
[class*="st-key-poster_intensity_medium"] [data-testid="stMetricValue"] { color: #B97F00; }
[class*="st-key-poster_intensity_low"] [data-testid="stMetricValue"] { color: #6F6B5F; }
[class*="st-key-kpis"] [data-testid="stMetricValue"] {
  font-family: "Archivo Narrow", Archivo, sans-serif; font-weight: 700; font-size: 2.5rem; line-height: 1.1; }
@media (max-width: 640px) {
  [class*="st-key-poster"] [data-testid="stMetricValue"] { font-size: 3.2rem; }
  [class*="st-key-kpis"] [data-testid="stMetricValue"] { font-size: 1.9rem; }
}
</style>
"""


def inject_css():
    st.html(CSS)


def chart(fig, alt: str, key: str):
    st.plotly_chart(fig, width="stretch", config=charts.CONFIG, key=key, alt=alt, theme=None)


def facts(rows: list[tuple[str, str]], alt: str):
    """A two-column fact table with horizontal rules only, like a timetable's notes block."""
    st.table(pd.DataFrame(rows, columns=["Item", "Value"]), hide_index=True, hide_header=True,
             border="horizontal", alt=alt)


def definitions(items: list[tuple[str, str]]):
    st.markdown("\n".join(f"- **{term}**: {text}" for term, text in items))
