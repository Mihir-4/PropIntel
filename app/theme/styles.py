"""Colors and Plotly templates."""

COLORS = {
    "primary":         "#2563EB",
    "primary_light":   "#DBEAFE",
    "primary_dark":    "#1E40AF",
    "bg":              "#FFFFFF",
    "bg_secondary":    "#F8FAFC",
    "bg_tertiary":     "#F1F5F9",
    "border":          "#E2E8F0",
    "border_dark":     "#CBD5E1",
    "text_primary":    "#0F172A",
    "text_secondary":  "#475569",
    "text_muted":      "#94A3B8",
    "success":         "#10B981",
    "success_light":   "#D1FAE5",
    "warning":         "#F59E0B",
    "warning_light":   "#FEF3C7",
    "danger":          "#EF4444",
    "danger_light":    "#FEE2E2",
    "info":            "#06B6D4",
    "info_light":      "#CFFAFE",
    "buy":             "#10B981",
    "hold":            "#F59E0B",
    "sell":            "#EF4444",
}


PLOTLY_LAYOUT = {
    "font": {
        "family": "Inter, -apple-system, system-ui, sans-serif",
        "size": 12,
        "color": COLORS["text_primary"],
    },
    "title": {
        "font": {"size": 16, "color": COLORS["text_primary"]},
        "x": 0.0,
        "xanchor": "left",
    },
    "plot_bgcolor": COLORS["bg"],
    "paper_bgcolor": COLORS["bg"],
    "colorway": [
        COLORS["primary"], COLORS["success"], COLORS["warning"],
        COLORS["info"], COLORS["danger"], "#8B5CF6", "#EC4899",
    ],
    "xaxis": {
        "gridcolor": COLORS["border"],
        "linecolor": COLORS["border_dark"],
        "zeroline": False,
    },
    "yaxis": {
        "gridcolor": COLORS["border"],
        "linecolor": COLORS["border_dark"],
        "zeroline": False,
    },
    "margin": {"t": 50, "r": 20, "b": 40, "l": 50},
    "hoverlabel": {
        "bgcolor": COLORS["text_primary"],
        "font": {"color": "white", "family": "Inter, sans-serif"},
        "bordercolor": COLORS["text_primary"],
    },
}