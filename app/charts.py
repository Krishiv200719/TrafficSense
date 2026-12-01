"""Plotly figures in the "timetable poster" style: warm paper, ink, timetable yellow for the selected
item only, and intensity carried by label as well as colour. Every builder takes real aggregated data."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from trafficsense.intensity import INTENSITY_LABELS

PAPER = "#FBF9F3"
INK = "#16150F"
INK_2 = "#4A473D"
MUTED = "#6F6B5F"
RULE = "#E4DFD1"
YELLOW = "#FFD400"
INTENSITY_COLORS = {"Low": "#A39E8E", "Medium": "#B97F00", "High": "#D7261E"}
DAY_TYPE_COLORS = {"Weekday": INK, "Weekend": "#8C887C"}
TEXT_FONT = "Archivo, Helvetica, Arial, sans-serif"
NUM_FONT = "Archivo Narrow, Archivo, Helvetica, Arial, sans-serif"
BG = "rgba(0,0,0,0)"

pio.templates["timetable"] = go.layout.Template(layout=go.Layout(
    font=dict(family=TEXT_FONT, color=INK, size=15),
    paper_bgcolor=BG, plot_bgcolor=BG,
    colorway=[INK, "#8C887C", "#B97F00", "#D7261E", "#5C7A99"],
    margin=dict(l=8, r=12, t=14, b=8),
    xaxis=dict(gridcolor=RULE, linecolor=INK, zeroline=False, ticks="outside", tickcolor=INK, ticklen=4,
               tickfont=dict(family=NUM_FONT, color=INK_2, size=14), title=dict(font=dict(color=MUTED, size=13)),
               automargin=True, showline=True),
    yaxis=dict(gridcolor=RULE, linecolor=INK, zeroline=False, tickfont=dict(family=NUM_FONT, color=INK_2, size=14),
               title=dict(font=dict(color=MUTED, size=13)), automargin=True, separatethousands=True),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text="",
                font=dict(color=INK_2, size=14), bgcolor=BG, traceorder="normal"),
    hoverlabel=dict(bgcolor=INK, bordercolor=INK, font=dict(family=TEXT_FONT, color=PAPER, size=14)),
    bargap=0.25,
))
pio.templates.default = "timetable"

VOL = "Vehicles per hour"
HOURS = [f"{h:02d}:00" for h in range(24)]
CONFIG = {"displayModeBar": False}  # no toolbar: nothing on a chart that looks clickable and is not


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def _hour_axis(fig, title="Hour of day"):
    fig.update_xaxes(title=title, tickmode="array", tickvals=list(range(0, 24, 3)), ticktext=HOURS[::3],
                     range=[-0.6, 23.6])
    return fig


def _band(fig, x, lo, hi, color, alpha=0.16):
    fig.add_trace(go.Scatter(x=list(x) + list(x)[::-1], y=list(hi) + list(lo)[::-1], fill="toself",
                             fillcolor=_rgba(color, alpha), line=dict(width=0), hoverinfo="skip", showlegend=False))


# ------------------------------------------------------------ signature move

def timetable(hours: pd.Series, volumes: pd.Series, labels: pd.Series, thresholds, selected: int | None = None,
              vmax: float | None = None, row_px: int = 30):
    """The day as a departure poster: one row per hour, a big hour numeral, a bar, the value and its class.

    The selected hour gets the timetable-yellow row; classes are written out, not only coloured."""
    hours, volumes, labels = list(hours), list(volumes), [str(x) for x in labels]
    vmax = vmax or max(volumes) * 1.0
    ylab = [f"{h:02d}" for h in hours]
    fig = go.Figure()
    if selected is not None and selected in hours:
        fig.add_shape(type="rect", xref="paper", x0=-0.09, x1=1.0, yref="y", y0=hours.index(selected) - 0.5,
                      y1=hours.index(selected) + 0.5, fillcolor=YELLOW, line_width=0, layer="below")
    for x, name in ((thresholds.lower, "Medium from"), (thresholds.upper, "High from")):
        fig.add_vline(x=x, line=dict(color=INK, width=1, dash="dot"), layer="below")
        fig.add_annotation(x=x, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                           text=f"{name} {x:,.0f}", font=dict(size=12, color=MUTED))
    fig.add_trace(go.Bar(
        y=list(range(len(hours))), x=volumes, orientation="h", width=0.62,
        marker=dict(color=[INTENSITY_COLORS.get(l, MUTED) for l in labels], line=dict(width=0)),
        text=[f"<b>{v:,.0f}</b>  {l}" for v, l in zip(volumes, labels)], textposition="outside",
        textfont=dict(family=NUM_FONT, size=15, color=INK), cliponaxis=False,
        customdata=list(zip(ylab, labels)),
        hovertemplate="%{customdata[0]}:00 · %{x:,.0f} veh/h · %{customdata[1]}<extra></extra>"))
    fig.update_layout(height=row_px * len(hours) + 60, showlegend=False, bargap=0.3,
                      margin=dict(l=8, r=110, t=34, b=8))
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(hours))), ticktext=ylab, autorange="reversed",
                     showgrid=False, showline=False, ticks="",
                     tickfont=dict(family=NUM_FONT, size=20, color=INK, weight=700), fixedrange=True)
    fig.update_xaxes(range=[0, vmax * 1.02], showgrid=False, showline=False, ticks="", showticklabels=False,
                     fixedrange=True)
    return fig


# ------------------------------------------------------------------ overview

def volume_histogram(volumes: pd.Series, thresholds, height=340):
    fig = go.Figure()
    top = float(volumes.max())
    edges = [0, thresholds.lower, thresholds.upper, top + 100]
    for lab, lo, hi in zip(INTENSITY_LABELS, edges[:-1], edges[1:]):
        fig.add_trace(go.Histogram(x=volumes[(volumes >= lo) & (volumes < hi)],
                                   xbins=dict(start=0, end=top + 100, size=100), name=lab,
                                   marker_color=INTENSITY_COLORS[lab], marker_line_width=0,
                                   hovertemplate=f"{lab}<br>%{{x}} veh/h · %{{y:,}} hours<extra></extra>"))
    for x in (thresholds.lower, thresholds.upper):
        fig.add_vline(x=x, line=dict(color=INK, width=1, dash="dot"))
    fig.update_layout(height=height, barmode="overlay", bargap=0.05, margin=dict(l=8, r=12, t=46, b=8))
    fig.update_xaxes(title=VOL, separatethousands=True)
    fig.update_yaxes(title="Hours")
    return fig


def intensity_split(counts: pd.DataFrame, height=230):
    """counts: services.intensity_counts → one stacked bar per period."""
    fig = go.Figure()
    for lab in INTENSITY_LABELS:
        c = counts[counts["intensity"] == lab].set_index("split").reindex(["Train", "Test"])
        fig.add_trace(go.Bar(
            y=["Training years", "Test year"], x=c["share"], name=lab, orientation="h",
            marker=dict(color=INTENSITY_COLORS[lab], line=dict(color=PAPER, width=2)), customdata=c["hours"],
            text=[f"{lab} {s:.0%}" for s in c["share"]], textposition="inside", insidetextanchor="middle",
            textfont=dict(color=PAPER if lab != "Low" else INK, size=14, family=NUM_FONT),
            hovertemplate=f"{lab}: %{{customdata:,}} hours (%{{x:.1%}})<extra></extra>"))
    fig.update_layout(barmode="stack", height=height, bargap=0.4, showlegend=False, margin=dict(t=8))
    fig.update_xaxes(tickformat=".0%", range=[0, 1], showgrid=False)
    fig.update_yaxes(autorange="reversed", showline=False, tickfont=dict(family=TEXT_FONT, size=14, color=INK))
    return fig


def hourly_lines(profile: pd.DataFrame, by: str = "day_type", height=360):
    """profile: services.hourly_profile(df, by)."""
    fig = go.Figure()
    for key, g in profile.groupby(by, observed=True):
        color = DAY_TYPE_COLORS.get(key, INK)
        _band(fig, g["hour"], g["q25"], g["q75"], color, 0.12)
        fig.add_trace(go.Scatter(x=g["hour"], y=g["mean"], name=str(key), mode="lines+markers",
                                 line=dict(color=color, width=3, dash="solid" if key != "Weekend" else "dash"),
                                 marker=dict(size=6), customdata=g[["median", "hours"]],
                                 hovertemplate=f"<b>{key}</b> %{{x}}:00<br>mean %{{y:,.0f}} veh/h · "
                                               "%{customdata[1]:,} hours<extra></extra>"))
    fig.update_layout(height=height, margin=dict(l=8, r=12, t=46, b=8))
    fig.update_yaxes(title=VOL, rangemode="tozero")
    return _hour_axis(fig)


def hourly_single(profile: pd.DataFrame, height=360):
    fig = go.Figure()
    _band(fig, profile["hour"], profile["q25"], profile["q75"], INK, 0.12)
    fig.add_trace(go.Scatter(x=profile["hour"], y=profile["mean"], mode="lines+markers",
                             line=dict(color=INK, width=3), marker=dict(size=6),
                             customdata=profile[["q25", "q75"]],
                             hovertemplate="%{x}:00 · mean %{y:,.0f} veh/h<br>middle 50%: "
                                           "%{customdata[0]:,.0f} – %{customdata[1]:,.0f}<extra></extra>"))
    fig.update_layout(height=height, showlegend=False)
    fig.update_yaxes(title=VOL, rangemode="tozero")
    return _hour_axis(fig)


# ----------------------------------------------------------------- analytics

def hour_day_heatmap(df: pd.DataFrame, height=360):
    pivot = (df.groupby(["day_name", "hour"], observed=True)["traffic_volume"].mean()
             .unstack("hour").reindex(columns=range(24)))
    fig = go.Figure(go.Heatmap(
        z=pivot.to_numpy(), x=HOURS, y=list(pivot.index.astype(str)),
        colorscale=[[0, "#F4F0E4"], [0.45, "#E9D27A"], [0.75, "#C98B12"], [1, "#16150F"]],
        colorbar=dict(title=dict(text="veh/h", font=dict(color=MUTED, size=12)), tickfont=dict(color=INK_2),
                      thickness=10, outlinewidth=0),
        hovertemplate="%{y} %{x}<br>mean %{z:,.0f} veh/h<extra></extra>", xgap=2, ygap=2))
    fig.update_layout(height=height, margin=dict(t=10))
    fig.update_xaxes(tickvals=HOURS[::3], showgrid=False, showline=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, showline=False,
                     tickfont=dict(family=TEXT_FONT, size=14, color=INK))
    return fig


def day_of_week_bars(df: pd.DataFrame, height=360):
    g = df.groupby("day_name", observed=True)["traffic_volume"]
    s = pd.DataFrame({"mean": g.mean(), "hours": g.size()}).reset_index()
    colors = [DAY_TYPE_COLORS["Weekend" if d in ("Saturday", "Sunday") else "Weekday"] for d in s["day_name"]]
    fig = go.Figure(go.Bar(x=[d[:3] for d in s["day_name"].astype(str)], y=s["mean"], marker_color=colors,
                           customdata=s[["day_name", "hours"]],
                           text=[f"{v:,.0f}" for v in s["mean"]], textposition="outside", cliponaxis=False,
                           textfont=dict(family=NUM_FONT, color=INK, size=15),
                           hovertemplate="%{customdata[0]}<br>mean %{y:,.0f} veh/h · %{customdata[1]:,} hours"
                                         "<extra></extra>"))
    fig.update_layout(height=height, showlegend=False)
    fig.update_yaxes(title="Mean vehicles per hour", rangemode="tozero")
    return fig


def monthly_trend(series: pd.DataFrame, by_month: pd.DataFrame, height=360):
    fig = make_subplots(rows=1, cols=2, column_widths=[0.66, 0.34], horizontal_spacing=0.08,
                        subplot_titles=("Monthly mean over time", "By calendar month"))
    fig.add_trace(go.Scatter(x=series["date_time"], y=series["mean_volume"], mode="lines+markers",
                             line=dict(color=INK, width=2.5), marker=dict(size=5), customdata=series["hours"],
                             hovertemplate="%{x|%b %Y}<br>mean %{y:,.0f} veh/h · %{customdata:,} hours"
                                           "<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Bar(x=by_month["label"], y=by_month["mean"], marker_color=INK,
                         hovertemplate="%{x}<br>mean %{y:,.0f} veh/h<extra></extra>"), row=1, col=2)
    fig.update_layout(height=height, showlegend=False, margin=dict(l=8, r=12, t=40, b=8))
    for ann in fig.layout.annotations:
        ann.update(font=dict(size=14, color=INK_2, family=TEXT_FONT))
    fig.update_yaxes(title_text="Mean vehicles per hour", row=1, col=1)
    lo = float(min(series["mean_volume"].min(skipna=True), by_month["mean"].min())) * 0.9
    fig.update_yaxes(range=[lo, None], row=1, col=2)
    return fig


def weather_box(df: pd.DataFrame, order: list[str], height=400):
    fig = go.Figure()
    for w in order:
        v = df.loc[df["weather_main"] == w, "traffic_volume"]
        fig.add_trace(go.Box(y=v, name=w, marker_color=INK, line=dict(width=1.5, color=INK),
                             fillcolor=_rgba("#FFD400", 0.55), boxpoints=False, hoverinfo="y+name"))
    fig.update_layout(height=height, showlegend=False)
    fig.update_xaxes(tickfont=dict(family=TEXT_FONT, size=13, color=INK))
    fig.update_yaxes(title=VOL, rangemode="tozero")
    return fig


def temperature_curve(bins: pd.DataFrame, df: pd.DataFrame, height=400):
    fig = go.Figure()
    fig.add_trace(go.Histogram2d(x=df["temp_c"], y=df["traffic_volume"], nbinsx=60, nbinsy=50,
                                 colorscale=[[0, "rgba(0,0,0,0)"], [0.0001, "#F1EDE1"], [0.5, "#D9CB98"],
                                             [1, "#8C887C"]],
                                 showscale=False, hovertemplate="%{x} °C · %{y} veh/h<br>%{z} hours<extra></extra>"))
    fig.add_trace(go.Scatter(x=bins["temp_mid"], y=bins["mean"], mode="lines+markers", name="Mean",
                             line=dict(color=INK, width=3), marker=dict(size=6), customdata=bins["hours"],
                             hovertemplate="%{x:.1f} °C · mean %{y:,.0f} veh/h<br>%{customdata:,} hours"
                                           "<extra></extra>"))
    fig.update_layout(height=height, showlegend=False)
    fig.update_xaxes(title="Temperature (°C)", showgrid=False)
    fig.update_yaxes(title=VOL, showgrid=False)
    return fig


def intensity_by_hour(df: pd.DataFrame, height=360):
    share = (df.groupby(["hour", "intensity"], observed=False).size()
             .groupby(level=0).transform(lambda s: s / s.sum()).rename("share").reset_index())
    fig = go.Figure()
    for lab in INTENSITY_LABELS:
        s = share[share["intensity"] == lab]
        fig.add_trace(go.Bar(x=s["hour"], y=s["share"], name=lab, marker_color=INTENSITY_COLORS[lab],
                             marker_line=dict(color=PAPER, width=1),
                             hovertemplate=f"%{{x}}:00 · {lab} %{{y:.0%}}<extra></extra>"))
    fig.update_layout(barmode="stack", height=height, bargap=0.1, margin=dict(l=8, r=12, t=46, b=8))
    fig.update_yaxes(tickformat=".0%", title="Share of hours", range=[0, 1])
    return _hour_axis(fig)


# ---------------------------------------------------------------- prediction

def day_vs_history(day: pd.DataFrame, history: pd.DataFrame, hour: int, height=330):
    fig = go.Figure()
    _band(fig, history["hour"], history["q25"], history["q75"], "#8C887C", 0.2)
    fig.add_trace(go.Scatter(x=history["hour"], y=history["median"], name="Observed median, similar days",
                             mode="lines", line=dict(color="#8C887C", width=2, dash="dash"),
                             hovertemplate="%{x}:00 · observed median %{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=day["hour"], y=day["predicted_volume"], name="Predicted for this day",
                             mode="lines+markers", line=dict(color=INK, width=3), marker=dict(size=6),
                             hovertemplate="%{x}:00 · predicted %{y:,.0f}<extra></extra>"))
    sel = day[day["hour"] == hour]
    fig.add_trace(go.Scatter(x=sel["hour"], y=sel["predicted_volume"], mode="markers", showlegend=False,
                             marker=dict(size=16, color=YELLOW, line=dict(color=INK, width=2.5)), hoverinfo="skip"))
    fig.update_layout(height=height, margin=dict(l=8, r=12, t=46, b=8))
    fig.update_yaxes(title=VOL, rangemode="tozero")
    return _hour_axis(fig)


def week_windows(week: pd.DataFrame, windows, height=330):
    """Seven days × 24 hours of forecast volume; the recommended roadwork windows are outlined in yellow."""
    w = week.assign(day=week["date_time"].dt.normalize(), hour=week["date_time"].dt.hour)
    pivot = w.pivot_table(index="day", columns="hour", values="predicted_volume").reindex(columns=range(24))
    days = list(pivot.index)
    ylab = [f"{d:%a %d %b}" for d in days]
    fig = go.Figure(go.Heatmap(
        z=pivot.to_numpy(), x=list(range(24)), y=ylab,
        colorscale=[[0, "#F4F0E4"], [0.45, "#E9D27A"], [0.75, "#C98B12"], [1, "#16150F"]],
        colorbar=dict(title=dict(text="veh/h", font=dict(color=MUTED, size=12)), tickfont=dict(color=INK_2),
                      thickness=10, outlinewidth=0),
        hovertemplate="%{y} %{x}:00<br>forecast %{z:,.0f} veh/h<extra></extra>", xgap=2, ygap=2))
    for rank, win in enumerate(windows, 1):
        hours = pd.date_range(win.start, win.end - pd.Timedelta(hours=1), freq="h")
        for day, seg in pd.Series(hours, index=hours).groupby(hours.normalize()):
            if day not in days:
                continue
            y = days.index(day)
            fig.add_shape(type="rect", x0=seg.iloc[0].hour - 0.5, x1=seg.iloc[-1].hour + 0.5, y0=y - 0.5,
                          y1=y + 0.5, line=dict(color=YELLOW, width=4), fillcolor="rgba(0,0,0,0)")
        first = hours[0]
        fig.add_annotation(x=first.hour, y=ylab[days.index(first.normalize())], text=f"<b>{rank}</b>",
                           showarrow=False, font=dict(size=15, color=INK), bgcolor=YELLOW)
    fig.update_layout(height=height, margin=dict(t=10))
    fig.update_xaxes(tickvals=list(range(0, 24, 3)), ticktext=HOURS[::3], showgrid=False, showline=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, showline=False,
                     tickfont=dict(family=TEXT_FONT, size=14, color=INK))
    return fig


# ---------------------------------------------------------------- model page

def model_scores(table: pd.DataFrame, cv_col: str, std_col: str, test_col: str, selected: str, metric: str,
                 fmt: str = ",.0f", lower_is_better: bool = True, height=380):
    names = list(table.index)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=names, y=table[cv_col], name="Cross-validation, training years (mean ± sd)",
        marker=dict(color=[YELLOW if n == selected else PAPER for n in names], line=dict(color=INK, width=2)),
        error_y=dict(type="data", array=table[std_col], color=INK, thickness=1.5, width=7),
        hovertemplate=f"%{{x}}<br>CV {metric} %{{y:{fmt}}} ± %{{error_y.array:{fmt}}}<extra></extra>"))
    fig.add_trace(go.Bar(
        x=names, y=table[test_col], name="Test year, Oct 2017 – Sep 2018",
        marker=dict(color=INK, line=dict(color=INK, width=2)),
        text=[format(v, fmt) for v in table[test_col]], textposition="outside", cliponaxis=False,
        textfont=dict(family=NUM_FONT, size=14, color=INK),
        hovertemplate=f"%{{x}}<br>test {metric} %{{y:{fmt}}}<extra></extra>"))
    fig.update_layout(barmode="group", height=height, bargap=0.3, bargroupgap=0.08, margin=dict(l=8, r=12, t=46, b=8))
    fig.update_xaxes(tickfont=dict(family=TEXT_FONT, size=14, color=INK))
    fig.update_yaxes(title=f"{metric} ({'lower' if lower_is_better else 'higher'} is better)")
    if not lower_is_better:
        lo = float(min(table[cv_col].min(), table[test_col].min()))
        fig.update_yaxes(range=[max(0, lo - 0.06), 1])
    return fig


def confusion_heatmap(cm: pd.DataFrame, height=380):
    counts = cm.to_numpy()
    share = counts / counts.sum(axis=1, keepdims=True)
    labs = list(INTENSITY_LABELS)
    text = [[f"<b>{c:,}</b><br>{s:.0%}" for c, s in zip(rc, rs)] for rc, rs in zip(counts, share)]
    fig = go.Figure(go.Heatmap(
        z=share, x=labs, y=labs, text=text, texttemplate="%{text}", zmin=0, zmax=1, xgap=3, ygap=3,
        colorscale=[[0, "#F4F0E4"], [0.5, "#F0D867"], [1, "#FFD400"]], showscale=False,
        textfont=dict(color=INK, size=17, family=NUM_FONT),
        hovertemplate="actual %{y} → predicted %{x}<br>%{z:.1%} of actual %{y}<extra></extra>"))
    fig.update_layout(height=height, margin=dict(t=10))
    fig.update_xaxes(title="Predicted class", showgrid=False, showline=False,
                     tickfont=dict(family=TEXT_FONT, size=15, color=INK))
    fig.update_yaxes(title="Actual class", autorange="reversed", showgrid=False, showline=False,
                     tickfont=dict(family=TEXT_FONT, size=15, color=INK))
    return fig


def actual_vs_predicted(frame: pd.DataFrame, thresholds, height=360):
    fig = go.Figure()
    for y in (thresholds.lower, thresholds.upper):
        fig.add_hline(y=y, line=dict(color=MUTED, width=1, dash="dot"))
    fig.add_trace(go.Scatter(x=frame["date_time"], y=frame["actual"], name="Actual", mode="lines",
                             line=dict(color="#8C887C", width=2),
                             hovertemplate="%{x|%a %d %b %H:00}<br>actual %{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=frame["date_time"], y=frame["predicted"], name="Predicted", mode="lines",
                             line=dict(color=INK, width=2.5),
                             hovertemplate="%{x|%a %d %b %H:00}<br>predicted %{y:,.0f}<extra></extra>"))
    fig.update_layout(height=height, hovermode="x unified", margin=dict(l=8, r=12, t=46, b=8))
    fig.update_yaxes(title=VOL, rangemode="tozero")
    fig.update_xaxes(tickformat="%a %d %b")
    return fig


# ------------------------------------------------- EDA required by the project brief

def correlation_heatmap(corr: pd.DataFrame, height=460):
    labels = list(corr.columns)
    fig = go.Figure(go.Heatmap(
        z=corr.to_numpy(), x=labels, y=labels, zmin=-1, zmax=1, xgap=2, ygap=2,
        colorscale=[[0, "#3B5B7A"], [0.5, "#F4F0E4"], [1, "#D7261E"]],
        text=[[f"{v:+.2f}" for v in row] for row in corr.to_numpy()], texttemplate="%{text}",
        textfont=dict(family=NUM_FONT, size=13, color=INK),
        colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(color=INK_2)),
        hovertemplate="%{y} × %{x}: %{z:+.2f}<extra></extra>"))
    fig.update_layout(height=height, margin=dict(t=10))
    fig.update_xaxes(showgrid=False, showline=False, tickfont=dict(family=TEXT_FONT, size=13, color=INK))
    fig.update_yaxes(showgrid=False, showline=False, autorange="reversed",
                     tickfont=dict(family=TEXT_FONT, size=13, color=INK))
    return fig


def pair_plot(rows: pd.DataFrame, columns: dict, height=620):
    fig = go.Figure()
    for lab in INTENSITY_LABELS:
        r = rows[rows["intensity"] == lab]
        fig.add_trace(go.Splom(
            dimensions=[dict(label=name, values=r[col]) for col, name in columns.items()], name=lab,
            marker=dict(color=INTENSITY_COLORS[lab], size=3.5, opacity=0.45, line=dict(width=0)),
            diagonal_visible=False, showupperhalf=False, hoverinfo="skip"))
    fig.update_layout(height=height, dragmode="select", margin=dict(l=8, r=12, t=46, b=8))
    axis = dict(gridcolor=RULE, linecolor=INK, showline=True, zeroline=False,
                tickfont=dict(family=NUM_FONT, size=12, color=INK_2), title=dict(font=dict(size=13, color=INK)))
    for i in range(1, len(columns) + 1):
        fig.update_layout(**{f"xaxis{i if i > 1 else ''}": axis, f"yaxis{i if i > 1 else ''}": axis})
    return fig


def count_plot(counts: pd.DataFrame, height=400):
    fig = go.Figure()
    for lab in INTENSITY_LABELS:
        c = counts[counts["intensity"] == lab]
        fig.add_trace(go.Bar(x=c["weather_main"].astype(str), y=c["hours"], name=lab,
                             marker=dict(color=INTENSITY_COLORS[lab], line=dict(color=PAPER, width=1)),
                             hovertemplate=f"%{{x}} · {lab}: %{{y:,}} hours<extra></extra>"))
    fig.update_layout(barmode="stack", height=height, bargap=0.25, margin=dict(l=8, r=12, t=46, b=8))
    fig.update_xaxes(tickfont=dict(family=TEXT_FONT, size=13, color=INK))
    fig.update_yaxes(title="Hours (count)")
    return fig


def temperature_scatter(df: pd.DataFrame, bins: pd.DataFrame, height=420):
    fig = go.Figure()
    for lab in INTENSITY_LABELS:
        d = df[df["intensity"] == lab].dropna(subset=["temp_c"])
        fig.add_trace(go.Scattergl(x=d["temp_c"], y=d["traffic_volume"], mode="markers", name=lab,
                                   marker=dict(color=INTENSITY_COLORS[lab], size=3, opacity=0.35),
                                   hovertemplate=f"{lab}<br>%{{x:.1f}} °C · %{{y:,}} veh/h<extra></extra>"))
    fig.add_trace(go.Scatter(x=bins["temp_mid"], y=bins["mean"], mode="lines+markers", name="Mean per 2.5 °C",
                             line=dict(color=INK, width=3), marker=dict(size=6),
                             hovertemplate="%{x:.1f} °C · mean %{y:,.0f} veh/h<extra></extra>"))
    fig.update_layout(height=height, margin=dict(l=8, r=12, t=46, b=8))
    fig.update_xaxes(title="Temperature (°C)")
    fig.update_yaxes(title=VOL)
    return fig


# ------------------------------------------------- model diagnostics

def predicted_vs_actual(frame: pd.DataFrame, height=420):
    top = float(max(frame["actual"].max(), frame["predicted"].max())) * 1.03
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=frame["actual"], y=frame["predicted"], mode="markers", name="Test-year hour",
                               marker=dict(color=INK, size=3, opacity=0.25),
                               hovertemplate="actual %{x:,.0f} · predicted %{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="Perfect prediction",
                             line=dict(color="#D7261E", width=2, dash="dash"), hoverinfo="skip"))
    fig.update_layout(height=height, margin=dict(l=8, r=12, t=46, b=8))
    fig.update_xaxes(title="Actual vehicles per hour", range=[0, top])
    fig.update_yaxes(title="Predicted vehicles per hour", range=[0, top])
    return fig


def residual_histogram(frame: pd.DataFrame, height=420):
    res = frame["predicted"] - frame["actual"]
    fig = go.Figure(go.Histogram(x=res, xbins=dict(size=50), marker_color=INK, marker_line_width=0,
                                 hovertemplate="error %{x} veh/h · %{y:,} hours<extra></extra>"))
    fig.add_vline(x=0, line=dict(color="#D7261E", width=2, dash="dash"))
    fig.update_layout(height=height, showlegend=False)
    fig.update_xaxes(title="Predicted − actual (veh/h)", range=[-2000, 2000])
    fig.update_yaxes(title="Hours")
    return fig


def importance_bars(imp: pd.Series, height=340):
    fig = go.Figure(go.Bar(x=imp.to_numpy(), y=list(imp.index), orientation="h",
                           marker=dict(color=[YELLOW if v == imp.max() else INK for v in imp], line=dict(color=INK, width=1.5)),
                           text=[f"{v:,.0f}" for v in imp], textposition="outside", cliponaxis=False,
                           textfont=dict(family=NUM_FONT, size=14, color=INK),
                           hovertemplate="%{y}: RMSE +%{x:,.0f} veh/h when shuffled<extra></extra>"))
    fig.update_layout(height=height, showlegend=False, margin=dict(l=8, r=48, t=14, b=8))
    fig.update_xaxes(title="Increase in RMSE when the column is shuffled (vehicles per hour)")
    fig.update_yaxes(tickfont=dict(family=TEXT_FONT, size=14, color=INK), showgrid=False)
    return fig
