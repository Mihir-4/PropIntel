"""Risk and confidence gauge charts."""
import plotly.graph_objects as go
from app.theme import COLORS


def risk_gauge(score: float, category: str):
    """0-100 risk score gauge."""
    color = {"Low": COLORS["success"], "Medium": COLORS["warning"], "High": COLORS["danger"]}.get(
        category, COLORS["warning"]
    )
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": f"Risk: {category}", "font": {"size": 14}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": COLORS["border"]},
            "bar": {"color": color, "thickness": 0.7},
            "bgcolor": COLORS["bg_secondary"],
            "borderwidth": 0,
            "steps": [
                {"range": [0, 33],  "color": COLORS["success_light"]},
                {"range": [33, 66], "color": COLORS["warning_light"]},
                {"range": [66, 100],"color": COLORS["danger_light"]},
            ],
        },
        number={"font": {"size": 36, "color": COLORS["text_primary"]}},
    ))
    fig.update_layout(height=220, margin=dict(t=40, b=10, l=20, r=20),
                      paper_bgcolor=COLORS["bg"])
    return fig