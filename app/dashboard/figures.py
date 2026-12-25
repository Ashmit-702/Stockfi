"""
dashboard/figures.py - Charts, and the seal.
Colours mirror the custom properties in assets/custom.css.
"""

from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.graph_objects as go

SURFACE = "#F8FAF6"
INK = "#13231D"
MUTED = "#52635B"
LINE = "#D5DED6"
UP = "#0B7F5F"
DOWN = "#C8442B"
NEUTRAL = "#B4C0B8"
FONT = "Archivo, Arial, sans-serif"

UP_ON_INK, DOWN_ON_INK, FLAT_ON_INK = "#84DDB9", "#F59C82", "#8CA398"

RANGES = {"3M": 63, "6M": 126, "1Y": 252, "5Y": None}


def _base(fig: go.Figure, height: int, **layout) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=12, color=MUTED), margin=dict(t=12, b=28, l=4, r=4),
        hoverlabel=dict(bgcolor=INK, bordercolor=INK, font=dict(family=FONT, size=12, color="#FFFFFF")),
        showlegend=False, dragmode=False, **layout)
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE, tickcolor=LINE, fixedrange=True)
    fig.update_yaxes(gridcolor=LINE, gridwidth=1, zeroline=False, side="right", fixedrange=True)
    return fig


def price_figure(df: pd.DataFrame, outlook: dict, sign: str, span: str) -> go.Figure:
    days = RANGES[span]
    df = df.iloc[-days:] if days else df
    hover = "%{x|%d %b %Y}<br>"
    fig = go.Figure()

    dates = outlook["dates"]
    for low, high, opacity, label in (("p10", "p90", 0.10, "8 in 10"), ("p25", "p75", 0.16, "5 in 10")):
        fig.add_scatter(x=dates + dates[::-1], y=outlook[high] + outlook[low][::-1], fill="toself", mode="lines",
                        fillcolor=f"rgba(19,35,29,{opacity})", line=dict(width=0), hoverinfo="skip", name=label)
    for key, label in (("p90", "9 in 10 paths end below"), ("p10", "9 in 10 paths end above")):
        fig.add_scatter(x=dates[1:], y=outlook[key][1:], mode="lines", line=dict(color=MUTED, width=1),
                        hovertemplate=f"{hover}{label} {sign}%{{y:,.2f}}<extra></extra>")

    if days:
        text = [f"{d:%d %b %Y}<br>Open {sign}{o:,.2f}<br>High {sign}{h:,.2f}<br>Low {sign}{lo:,.2f}<br>Close {sign}{c:,.2f}"
                for d, o, h, lo, c in zip(df.index, df["Open"], df["High"], df["Low"], df["Close"])]
        # Rising days are hollow and falling days filled, so direction never rests on colour alone.
        fig.add_candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
                            increasing=dict(line=dict(color=UP, width=1.2), fillcolor=SURFACE),
                            decreasing=dict(line=dict(color=DOWN, width=1.2), fillcolor=DOWN),
                            text=text, hoverinfo="text")
    else:
        fig.add_scatter(x=df.index, y=df["Close"], mode="lines", line=dict(color=INK, width=2),
                        hovertemplate=f"{hover}Close {sign}%{{y:,.2f}}<extra></extra>")

    for key, shift in (("p90", 9), ("p10", -9)):
        fig.add_annotation(x=dates[-1], y=outlook[key][-1], text=f"{sign}{outlook[key][-1]:,.0f}", showarrow=False,
                           yshift=shift, xanchor="right", font=dict(color=INK, size=12))
    _base(fig, 400, xaxis_rangeslider_visible=False, hovermode="closest")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])] if days else None)
    fig.update_yaxes(tickprefix=sign, tickformat=",.0f")
    return fig


def relative_figure(df: pd.DataFrame, name: str, benchmark: str, span: str) -> go.Figure:
    days = RANGES[span]
    df = (df.iloc[-days:] if days else df).dropna(subset=["Benchmark"])
    fig = go.Figure()
    ends = []
    for column, label, colour in (("Benchmark", benchmark, "#8A9A91"), ("Close", name, INK)):
        y = df[column] / df[column].iloc[0] * 100
        ends.append((float(y.iloc[-1]), label))
        fig.add_scatter(x=df.index, y=y, mode="lines", line=dict(color=colour, width=2), name=label,
                        hovertemplate=f"{label} %{{y:.1f}}<extra></extra>")
    ends.sort()
    spread = (max(t.y.max() for t in fig.data) - min(t.y.min() for t in fig.data)) or 1
    nudge = 9 if (ends[1][0] - ends[0][0]) / spread < 0.05 else 0  # only when the labels would touch
    for (value, label), shift in zip(ends, (-nudge, nudge)):
        fig.add_annotation(x=1, xref="paper", y=value, text=f"{label} {value:.0f}", showarrow=False, xanchor="left",
                           xshift=6, yshift=shift, font=dict(color=INK, size=12))
    _base(fig, 400, hovermode="x unified")
    fig.update_yaxes(side="left")
    fig.update_layout(margin_r=16 + 7 * max(len(label) + 4 for _, label in ends), hoverlabel=dict(bgcolor=SURFACE, bordercolor=LINE, font=dict(color=INK)))
    fig.update_xaxes(hoverformat="%d %b %Y")
    return fig


def tone_figure(daily: list[dict]) -> go.Figure:
    df = pd.DataFrame(daily)
    fig = go.Figure()
    for column, direction, colour, label in (("positive", 1, UP, "positive"), ("negative", -1, DOWN, "negative")):
        fig.add_bar(x=df["date"], y=df[column] * direction, marker=dict(color=colour, cornerradius=3),
                    customdata=df[[column, "neutral"]], width=0.55 * 86400000,
                    hovertemplate=f"%{{x|%d %b}}<br>%{{customdata[0]}} {label}, %{{customdata[1]}} neutral<extra></extra>")
    peak = max(int(df[["positive", "negative"]].to_numpy().max()), 2)
    _base(fig, 150, barmode="relative", hovermode="closest")
    step = max(1, int(np.ceil(peak / 2)))
    ticks = [-2 * step, -step, 0, step, 2 * step]
    fig.update_yaxes(range=[-2 * step - 0.3, 2 * step + 0.3], tickvals=ticks, ticktext=[str(abs(t)) for t in ticks],
                     zeroline=True, zerolinecolor=MUTED, zerolinewidth=1)
    fig.update_xaxes(type="date", tickformat="%d %b", nticks=5)
    return fig


def seal(parts: list[dict]) -> str:
    """
    A guilloche rosette, the engraved pattern on share certificates, drawn from the
    verdict. One ring per factor, outermost first; wave depth is the factor's strength
    and colour its direction. Returned as an image URI.
    """
    theta = np.linspace(0, 2 * np.pi, 721)
    paths = []
    for ring, part in enumerate(parts):
        value = part["value"]
        radius = 172 - ring * 27
        depth = 2.5 + 15 * abs(value)
        petals = 36 - ring * 6
        colour = FLAT_ON_INK if abs(value) < 0.05 else UP_ON_INK if value > 0 else DOWN_ON_INK
        for strand in range(7):
            r = radius + depth * np.sin(petals * theta + strand * 2 * np.pi / 7)
            points = "L".join(f"{200 + a:.1f} {200 + b:.1f}" for a, b in zip(r * np.cos(theta), r * np.sin(theta)))
            paths.append(f'<path d="M{points}Z" stroke="{colour}"/>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400"><g fill="none" stroke-width=".7" '
           f'stroke-opacity=".85">{"".join(paths)}</g></svg>')
    return "data:image/svg+xml," + quote(svg)
