"""Reusable Plotly chart templates."""
import plotly.graph_objects as go
import plotly.express as px
from app.theme import COLORS, PLOTLY_LAYOUT


def apply_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(**PLOTLY_LAYOUT)
    return fig


def forecast_chart(years: list, prices: list, current_price: float = None):
    """Line chart for price forecast."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=years, y=prices,
        mode="lines+markers",
        line=dict(color=COLORS["primary"], width=3),
        marker=dict(size=10, color=COLORS["primary"]),
        name="Forecast",
        hovertemplate="Year %{x}<br>₹%{y:,.0f}<extra></extra>",
    ))
    if current_price:
        fig.add_hline(
            y=current_price,
            line_dash="dash",
            line_color=COLORS["text_muted"],
            annotation_text="Current Price",
            annotation_position="top right",
        )
    fig.update_layout(
        title="Price Forecast",
        xaxis_title="Year",
        yaxis_title="Price (Rs)",
        height=350,
    )
    return apply_theme(fig)


def comparison_bar_chart(labels: list, values: list, title: str, value_label: str = "Value"):
    fig = go.Figure(go.Bar(
        x=values, y=labels,
        orientation="h",
        marker_color=COLORS["primary"],
    ))
    fig.update_layout(title=title, xaxis_title=value_label, yaxis_title="", height=400)
    return apply_theme(fig)