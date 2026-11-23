"""Charts for the Results page (pure: data in, Plotly figure out).

Colour encodes provider only (identity), from a validated categorical palette: slot 1 blue, slot 2 orange,
with the palette's own dark-mode steps. Shape is the secondary encoding: filled = the agent checked its scripts
against the database, open = it didn't. Every point has a direct label and a hover tooltip; text stays in the
theme's ink colours, never the series colour.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

PROVIDER_COLOURS = {
    "light": {"anthropic": "#2a78d6", "openai": "#eb6834"},
    "dark": {"anthropic": "#3987e5", "openai": "#d95926"},
}
PROVIDER_NAMES = {"anthropic": "Anthropic", "openai": "OpenAI"}


def short_label(row: pd.Series) -> str:
    """Model plus only the settings that vary are added by the caller; this is the compact point label."""
    parts = [row["model"], row["grounding"], f"reasoning {row['reasoning']}"]
    if not row.get("validate", True):
        parts.append("no db checks")
    return " · ".join(parts)


def cost_accuracy_figure(summary: pd.DataFrame, theme: str = "light") -> go.Figure:
    """Accuracy (with 95% CI) against cost per request, one point per setting, frontier per mode."""
    colours = PROVIDER_COLOURS["dark" if theme == "dark" else "light"]
    fig = go.Figure()
    data = summary.dropna(subset=["accuracy", "cost_per_request"])

    # Frontier first, so the points draw on top of it
    for mode, group in data[data["on_frontier"]].groupby("mode"):
        group = group.sort_values("cost_per_request")
        if len(group) > 1:
            fig.add_trace(go.Scatter(
                x=group["cost_per_request"], y=group["accuracy"], mode="lines", name=f"Frontier ({mode})",
                line={"width": 1.5, "dash": "dot", "color": "rgba(128,128,128,0.7)"}, hoverinfo="skip",
            ))

    for provider, group in data.groupby("provider"):
        colour = colours.get(provider, "#808080")
        checked = group["validate"].map(lambda v: str(v) in ("True", "true", "1"))
        fig.add_trace(go.Scatter(
            x=group["cost_per_request"],
            y=group["accuracy"],
            mode="markers+text",
            name=PROVIDER_NAMES.get(provider, provider),
            text=group.apply(short_label, axis=1),
            textposition="top center",
            textfont={"size": 11},
            marker={
                "size": 11,
                "color": [colour if c else "rgba(0,0,0,0)" for c in checked],
                "line": {"width": 2, "color": colour},
                "symbol": "circle",
            },
            error_y={
                "type": "data", "symmetric": False,
                "array": group["ci_high"] - group["accuracy"],
                "arrayminus": group["accuracy"] - group["ci_low"],
                "thickness": 1.5, "width": 4, "color": colour,
            },
            customdata=group[["setting", "requests", "ci_low", "ci_high", "cost_per_correct"]].to_numpy(),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>Accuracy %{y:.0%} (95% CI %{customdata[2]:.0%}–%{customdata[3]:.0%})"
                "<br>Cost per request $%{x:.5f}<br>Cost per correct answer $%{customdata[4]:.5f}"
                "<br>%{customdata[1]} graded requests<extra></extra>"
            ),
        ))

    fig.update_layout(
        height=460,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hovermode="closest",
    )
    fig.update_xaxes(title="Cost per request (USD, log scale)", type="log", tickprefix="$", showgrid=True,
                     gridwidth=0.5)
    fig.update_yaxes(title="Accuracy", tickformat=".0%", range=[-0.05, 1.12], showgrid=True, gridwidth=0.5)
    return fig
