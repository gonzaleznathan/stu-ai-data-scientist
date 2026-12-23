"""Plotly figures. Every chart shows one series, so there is one color; gray marks a baseline or reference."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src import config
from src.tools.base import ToolResult

BLUE, GRAY = "#257de0", "#a3a8b0"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
MAX_POINTS = 2_000


def _plain(text: object) -> str:
    """Plotly reads some HTML tags in labels, so uploaded names are escaped."""
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _style(fig: go.Figure, height: int, x: str, y: str) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=8, r=24, t=16, b=8), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font=dict(color=INK, size=13), showlegend=False, hoverlabel=dict(bgcolor=SURFACE, font_color=INK))
    fig.update_xaxes(title=_plain(x), gridcolor=GRID, zeroline=False, automargin=True, title_font_color=MUTED)
    fig.update_yaxes(title=_plain(y), gridcolor=GRID, zeroline=False, automargin=True, title_font_color=MUTED)
    return fig


def _bars(names: list[str], values: list[float], x: str, y: str) -> go.Figure:
    colors = [GRAY if n.startswith("Baseline") else BLUE for n in names]
    whole = all(float(v).is_integer() for v in values) or max(values) >= 1000
    fig = go.Figure(go.Bar(
        y=[_plain(n) for n in names], x=values, orientation="h", marker=dict(color=colors, cornerradius=4), cliponaxis=False,
        text=[f"{v:,.0f}" if whole else f"{v:.1f}" for v in values], textposition="outside", textfont_color=INK,
        hovertemplate="%{y}: %{x:,.1f}<extra></extra>"))
    _style(fig, 90 + 46 * len(names), x, y)
    fig.update_layout(bargap=0.35)
    fig.update_xaxes(range=[0, max(values) * 1.15 or 1])
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category")
    return fig


def _boxes(data: pd.DataFrame, group: str, value: str) -> go.Figure:
    fig = go.Figure()
    order = data.groupby(group)[value].median().sort_values(ascending=False).index
    for level in order:
        fig.add_box(x=data.loc[data[group] == level, value], name=_plain(level), orientation="h", marker=dict(color=BLUE, size=5),
                    line_width=2, boxmean=True, fillcolor="rgba(37,125,224,0.15)", hoverlabel_namelength=-1)
    _style(fig, 110 + 60 * len(order), value, group)
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category")
    return fig


def figure(result: ToolResult) -> tuple[go.Figure, str]:
    """The chart for a result, and a sentence on how to read it."""
    spec = result.chart
    data: pd.DataFrame = spec["data"]
    x, y = spec.get("x"), spec.get("y")
    if spec["type"] == "histogram":
        fig = go.Figure(go.Histogram(x=data[y], nbinsx=30, marker=dict(color=BLUE, line=dict(color=SURFACE, width=2)),
                                     hovertemplate="%{x}: %{y:,} rows<extra></extra>"))
        return _style(fig, 340, y, "Rows"), "Taller bars mean more rows with values in that range."
    if spec["type"] == "box":
        return _boxes(data, x, y), ("Each box holds the middle half of a group. The solid line is the median, the dashed line is the average, "
                                    "and dots are unusual values.")
    if spec["type"] == "bar":
        note = "Longer bars mean more error, so shorter is better." if y == "Typical error" else "Longer bars mean higher values."
        if any(str(n).startswith("Baseline") for n in data[x]):
            note += " Gray is the baseline."
        return _bars([str(n) for n in data[x]], [float(v) for v in data[y]], y, x), note
    if spec["type"] == "predicted":
        low, high = float(data.min().min()), float(data.max().max())
        fig = go.Figure(go.Scatter(x=[low, high], y=[low, high], mode="lines", line=dict(color=GRAY, width=2), hoverinfo="skip"))
        fig.add_scatter(x=data["Actual"], y=data["Predicted"], mode="markers", marker=dict(color=BLUE, size=8, opacity=0.6),
                        hovertemplate="Actual %{x:,.1f}<br>Predicted %{y:,.1f}<extra></extra>")
        return _style(fig, 420, "Actual", "Predicted"), "Each dot is a row the model had not seen. Dots on the gray line are perfect predictions."
    shown = data.sample(MAX_POINTS, random_state=config.SEED) if len(data) > MAX_POINTS else data
    fig = go.Figure(go.Scatter(x=shown[x], y=shown[y], mode="markers", marker=dict(color=BLUE, size=8, opacity=0.5),
                               hovertemplate="%{x:,.2f}, %{y:,.2f}<extra></extra>"))
    note = "Each dot is one row."
    if len(shown) < len(data):
        note = f"Each dot is one row. The chart shows a random {MAX_POINTS:,} of {len(data):,}; the calculation used all of them."
    return _style(fig, 420, x, y), note
