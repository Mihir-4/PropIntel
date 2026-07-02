"""
8_Future_Forecast.py
────────────────────
Future Price Forecast Page
Two tabs:
  1. Market Forecast   — city-level appreciation curves & rankings
  2. Property Forecast — single property forecast (Real + Custom sub-tabs)
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from app.theme import inject_css, COLORS
from app.utils.constants import (
    CITIES, BHK_OPTIONS, AMENITY_OPTIONS,
)
from app.utils.loaders import (
    load_properties, load_market_stats, load_locality_stats,
    load_model, load_preprocessor, get_localities_for_city,
)
from app.utils.formatting import format_inr, format_pct, format_area
from app.components import (
    divider, section_header, info_card, apply_theme,
    property_filter_inline, apply_filters, render_property_table,
)
from app.services.prediction_service import (
    predict_existing_property, predict_custom_property,
)
from src.engines.roi_engine import (
    LOCALITY_WEIGHT, AMENITY_WEIGHT,
)


# ── Page Config ───────────────────────────────────────────────────────────
st.set_page_config(page_title="Future Forecast", layout="wide")
inject_css(st)


# ── Resources ─────────────────────────────────────────────────────────────
df_all       = load_properties()
market_stats = load_market_stats()
loc_stats    = load_locality_stats()
model        = load_model()
preprocessor = load_preprocessor()


# ── Helpers ───────────────────────────────────────────────────────────────
def hex_to_rgba(hex_color: str, alpha: float = 0.2) -> str:
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _fmt_lakhs(val: float) -> str:
    val_l = val / 1e5
    if val_l >= 100:
        return f"₹{val_l/100:.2f} Cr"
    return f"₹{val_l:.1f}L"


def _project_price(
    base_price: float,
    annual_rate: float,      # e.g. 0.075 for 7.5%
    years: int,
) -> list:
    """Return list of prices for years 0..years (inclusive)."""
    return [round(base_price * (1 + annual_rate) ** t, 0) for t in range(years + 1)]


def _adjusted_rate_for_property(
    base_rate: float,               # decimal, e.g. 0.075
    locality_rank: float,           # 0-1
    amenity_score: float,           # 0-100
) -> float:
    """
    Mirror the ROI engine's adjustment formula so forecasts here match
    what the ROI engine produces on other pages.
    """
    locality_adj = LOCALITY_WEIGHT * (locality_rank - 0.5)
    amenity_adj  = AMENITY_WEIGHT  * (amenity_score / 100 - 0.5)
    return base_rate * (1 + locality_adj + amenity_adj)


# ─────────────────────────────────────────────────────────────────────────
# PAGE HEADER
# ─────────────────────────────────────────────────────────────────────────
st.title("Future Price Forecast")
st.markdown(
    f"<p style='color: {COLORS['text_secondary']}; font-size: 1rem;'>"
    f"Project property values 1, 3, 5, and 10 years into the future using "
    f"compound growth models calibrated to each city's historical appreciation rate."
    f"</p>",
    unsafe_allow_html=True,
)

divider()


# ─────────────────────────────────────────────────────────────────────────
# METHODOLOGY CARD (shown on every tab)
# ─────────────────────────────────────────────────────────────────────────
def render_forecast_methodology():
    st.markdown(
        f"""
        <div style="background: {COLORS['bg_secondary']};
                    border: 1px solid {COLORS['border']};
                    border-radius: 12px; padding: 1.25rem 1.5rem;
                    margin: 0.5rem 0 1.5rem 0;">
            <div style="font-size: 0.75rem; font-weight: 700;
                        color: {COLORS['text_muted']}; text-transform: uppercase;
                        letter-spacing: 0.05em; margin-bottom: 0.75rem;">
                Forecast Methodology
            </div>
            <div style="display: grid; grid-template-columns: 1.5fr 1fr 1fr;
                        gap: 1.25rem;">
                <div>
                    <div style="font-size: 0.9rem; color: {COLORS['text_primary']};
                                font-weight: 700; margin-bottom: 0.4rem;">
                        Compound Growth Formula
                    </div>
                    <div style="font-family: 'Courier New', monospace;
                                background: {COLORS['bg']};
                                border: 1px solid {COLORS['border']};
                                border-radius: 6px; padding: 0.5rem 0.75rem;
                                font-size: 0.85rem; color: {COLORS['text_primary']};">
                        FV = P × (1 + r)ⁿ
                    </div>
                    <div style="font-size: 0.75rem; color: {COLORS['text_muted']};
                                margin-top: 0.4rem;">
                        FV = Future value · P = Current price ·
                        r = adjusted annual rate · n = years
                    </div>
                </div>
                <div>
                    <div style="font-size: 0.9rem; color: {COLORS['text_primary']};
                                font-weight: 700; margin-bottom: 0.4rem;">
                        Locality Adjustment
                    </div>
                    <div style="font-size: 0.85rem; color: {COLORS['text_secondary']};
                                line-height: 1.5;">
                        Top-ranked localities appreciate
                        <b style="color: {COLORS['success']};">up to +12.5% faster</b>
                        than city average. Bottom-ranked areas grow slower.
                    </div>
                </div>
                <div>
                    <div style="font-size: 0.9rem; color: {COLORS['text_primary']};
                                font-weight: 700; margin-bottom: 0.4rem;">
                        Amenity Adjustment
                    </div>
                    <div style="font-size: 0.85rem; color: {COLORS['text_secondary']};
                                line-height: 1.5;">
                        Fully amenitized properties appreciate
                        <b style="color: {COLORS['success']};">~5% faster</b>
                        than bare units. Reflects buyer preference premium.
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs([
    "Market Forecast",
    "Property Forecast",
])


# ══════════════════════════════════════════════════════════════════════════
# TAB 1 — MARKET FORECAST
# ══════════════════════════════════════════════════════════════════════════
with tab1:

    st.markdown(
        f"<p style='color: {COLORS['text_secondary']}; margin: 1rem 0;'>"
        f"City-level appreciation trajectories using government-sourced "
        f"annual growth rates. Forecasts assume steady compounding — actual "
        f"market cycles will introduce short-term deviation."
        f"</p>",
        unsafe_allow_html=True,
    )

    render_forecast_methodology()

    # ── KPI Strip ─────────────────────────────────────────────────────────
    section_header("Market Growth at a Glance", "Aggregate appreciation across 7 cities")

    avg_appr    = market_stats["annual_appreciation_pct"].mean()
    max_appr    = market_stats["annual_appreciation_pct"].max()
    min_appr    = market_stats["annual_appreciation_pct"].min()
    fastest     = market_stats.loc[market_stats["annual_appreciation_pct"].idxmax(), "city"]
    slowest     = market_stats.loc[market_stats["annual_appreciation_pct"].idxmin(), "city"]

    k1, k2, k3, k4 = st.columns(4)
    with k1: st.metric("Avg Annual Growth", f"{avg_appr:.1f}%")
    with k2: st.metric("Fastest City", fastest, f"{max_appr:.1f}%/yr")
    with k3: st.metric("Slowest City", slowest, f"{min_appr:.1f}%/yr")
    with k4:
        spread = max_appr - min_appr
        st.metric("Growth Spread", f"{spread:.1f} pp",
                  help="Percentage-point gap between fastest and slowest cities")

    # ── Appreciation Rate Ranking ─────────────────────────────────────────
    section_header("Annual Appreciation Rate by City", "Base rate before locality/amenity adjustments")

    appr_sorted = market_stats.sort_values("annual_appreciation_pct", ascending=True)

    # Color by growth tier
    bar_colors = []
    for rate in appr_sorted["annual_appreciation_pct"]:
        if rate >= 8.5:   bar_colors.append(COLORS["success"])
        elif rate >= 7.0: bar_colors.append(COLORS["primary"])
        else:             bar_colors.append(COLORS["warning"])

    col1, col2 = st.columns([2, 1])

    with col1:
        fig_appr = go.Figure(go.Bar(
            x=appr_sorted["annual_appreciation_pct"],
            y=appr_sorted["city"],
            orientation="h",
            marker_color=bar_colors,
            text=[f"{r:.1f}%" for r in appr_sorted["annual_appreciation_pct"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Annual: %{x:.1f}%<extra></extra>",
        ))
        fig_appr.update_layout(
            title="Annual Appreciation Rate (%)",
            xaxis_title="Annual Growth Rate (%)",
            yaxis_title="",
            height=350,
            xaxis=dict(range=[0, max_appr * 1.2]),
        )
        st.plotly_chart(apply_theme(fig_appr), use_container_width=True)

    with col2:
        st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
        # Compound impact card
        five_yr_avg = ((1 + avg_appr/100) ** 5 - 1) * 100
        ten_yr_avg  = ((1 + avg_appr/100) ** 10 - 1) * 100

        info_card(
            "5-Year Compound (avg city)",
            f"+{five_yr_avg:.1f}%",
            f"₹1Cr → {_fmt_lakhs(1e7 * (1 + avg_appr/100)**5)}",
        )
        info_card(
            "10-Year Compound (avg city)",
            f"+{ten_yr_avg:.1f}%",
            f"₹1Cr → {_fmt_lakhs(1e7 * (1 + avg_appr/100)**10)}",
        )

    # ── City Growth Curves (₹1Cr baseline) ─────────────────────────────────
    section_header(
        "Growth Trajectories",
        "₹1 Crore investment projected over 10 years for each city",
    )

    years_range = list(range(0, 11))

    fig_curves = go.Figure()

    # Use PLOTLY_LAYOUT colorway for consistency across cities
    from app.theme.styles import PLOTLY_LAYOUT
    colorway = PLOTLY_LAYOUT["colorway"]

    for i, row in market_stats.iterrows():
        city_name = row["city"]
        rate = row["annual_appreciation_pct"] / 100
        prices = _project_price(1e7, rate, 10)   # ₹1 Cr = 1e7 rupees
        prices_cr = [p / 1e7 for p in prices]

        fig_curves.add_trace(go.Scatter(
            x=years_range,
            y=prices_cr,
            mode="lines+markers",
            name=city_name,
            line=dict(width=2.5, color=colorway[i % len(colorway)]),
            marker=dict(size=6),
            hovertemplate=(
                f"<b>{city_name}</b><br>"
                f"Year %{{x}}<br>"
                f"₹%{{y:.2f}} Cr<extra></extra>"
            ),
        ))

    fig_curves.update_layout(
        title="10-Year Compound Growth per City (₹1 Cr baseline)",
        xaxis_title="Years from today",
        yaxis_title="Property Value (₹ Crore)",
        height=450,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="right",  x=1,
        ),
    )
    st.plotly_chart(apply_theme(fig_curves), use_container_width=True)

    # ── Horizon Comparison Table ──────────────────────────────────────────
    section_header(
        "Horizon Comparison",
        "Absolute value of ₹1 Crore invested today, per city, at 1/3/5/10 years",
    )

    horizon_rows = []
    for _, row in market_stats.iterrows():
        rate = row["annual_appreciation_pct"] / 100
        horizon_rows.append({
            "City":        row["city"],
            "Rate":        f"{row['annual_appreciation_pct']:.1f}%",
            "Year 1":      _fmt_lakhs(1e7 * (1 + rate) ** 1),
            "Year 3":      _fmt_lakhs(1e7 * (1 + rate) ** 3),
            "Year 5":      _fmt_lakhs(1e7 * (1 + rate) ** 5),
            "Year 10":     _fmt_lakhs(1e7 * (1 + rate) ** 10),
            "5Y Gain":     f"+{((1+rate)**5 - 1)*100:.1f}%",
            "10Y Gain":    f"+{((1+rate)**10 - 1)*100:.1f}%",
        })

    horizon_df = pd.DataFrame(horizon_rows).sort_values(
        "10Y Gain",
        key=lambda s: s.str.rstrip("%").str.lstrip("+").astype(float),
        ascending=False,
    )

    st.dataframe(horizon_df, use_container_width=True, hide_index=True)

    # ── Growth vs Rental Yield Scatter ────────────────────────────────────
    section_header(
        "Growth vs Rental Yield Trade-off",
        "Cities favor either capital appreciation OR rental income — rarely both",
    )

    fig_tradeoff = go.Figure()

    for i, row in market_stats.iterrows():
        fig_tradeoff.add_trace(go.Scatter(
            x=[row["annual_appreciation_pct"]],
            y=[row["rental_yield_pct"]],
            mode="markers+text",
            name=row["city"],
            marker=dict(
                size=22,
                color=colorway[i % len(colorway)],
                line=dict(width=2, color=COLORS["bg"]),
            ),
            text=[row["city"]],
            textposition="top center",
            textfont=dict(size=11, color=COLORS["text_primary"]),
            hovertemplate=(
                f"<b>{row['city']}</b><br>"
                f"Appreciation: {row['annual_appreciation_pct']:.1f}%/yr<br>"
                f"Rental Yield: {row['rental_yield_pct']:.1f}%/yr<br>"
                f"Total: {row['annual_appreciation_pct']+row['rental_yield_pct']:.1f}%/yr"
                f"<extra></extra>"
            ),
            showlegend=False,
        ))

    # Quadrant lines at medians
    fig_tradeoff.add_vline(
        x=market_stats["annual_appreciation_pct"].median(),
        line_dash="dash", line_color=COLORS["border_dark"], line_width=1,
    )
    fig_tradeoff.add_hline(
        y=market_stats["rental_yield_pct"].median(),
        line_dash="dash", line_color=COLORS["border_dark"], line_width=1,
    )

    fig_tradeoff.update_layout(
        title="Capital Growth vs Rental Yield (annual %)",
        xaxis_title="Annual Appreciation (%)",
        yaxis_title="Rental Yield (%)",
        height=430,
        xaxis=dict(range=[
            market_stats["annual_appreciation_pct"].min() - 1,
            market_stats["annual_appreciation_pct"].max() + 1,
        ]),
        yaxis=dict(range=[
            market_stats["rental_yield_pct"].min() - 0.5,
            market_stats["rental_yield_pct"].max() + 0.5,
        ]),
    )
    st.plotly_chart(apply_theme(fig_tradeoff), use_container_width=True)

    st.markdown(
        f"<p style='color: {COLORS['text_muted']}; font-size: 0.8rem;'>"
        f"Dashed lines show the median across all 7 cities. "
        f"Top-right quadrant = best of both worlds. "
        f"Bangalore and Hyderabad lead on total returns "
        f"(appreciation + yield)."
        f"</p>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════
# TAB 2 — PROPERTY FORECAST
# ══════════════════════════════════════════════════════════════════════════
with tab2:

    st.markdown(
        f"<p style='color: {COLORS['text_secondary']}; margin: 1rem 0 1.5rem 0;'>"
        f"Detailed forecast for a single property. "
        f"Choose an existing listing or enter custom specifications."
        f"</p>",
        unsafe_allow_html=True,
    )

    sub_tab_real, sub_tab_custom = st.tabs([
        "Real Property",
        "Custom Property",
    ])

    # ══════════════════════════════════════════════════════════════════════
    # SHARED RENDER — full forecast panel
    # ══════════════════════════════════════════════════════════════════════
    def render_forecast_panel(
        base_price: float,
        city: str,
        locality: str,
        area_sqft: float,
        bhk: float,
        result: dict,
        header_label: str,
    ):
        """
        Renders the complete forecast panel:
          - identity banner
          - key horizon metrics
          - 10-year projection chart
          - annualized growth summary
          - vs city baseline comparison
          - rental income table
        """

        # ── Identity banner ────────────────────────────────────────────────
        st.markdown(
            f"""
            <div style="background: {COLORS['primary_light']};
                        border-left: 4px solid {COLORS['primary']};
                        padding: 1rem 1.25rem; border-radius: 8px;
                        margin-bottom: 1.25rem;">
                <div style="font-size: 0.75rem; color: {COLORS['primary_dark']};
                            font-weight: 600; text-transform: uppercase;
                            letter-spacing: 0.05em;">
                    {header_label}
                </div>
                <div style="font-size: 1.25rem; font-weight: 700;
                            color: {COLORS['text_primary']}; margin-top: 0.25rem;">
                    {locality}, {city}
                </div>
                <div style="color: {COLORS['text_secondary']}; font-size: 0.9rem;">
                    {int(bhk)} BHK · {format_area(area_sqft)} ·
                    Base value: {_fmt_lakhs(base_price)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Pull the effective annual rate from ROI engine result ─────────
        adj_pct = result.get("adjusted_appreciation_pct", None)
        if adj_pct is None or pd.isna(adj_pct):
            # Fallback — reconstruct from city base
            city_row = market_stats[market_stats["city"] == city].iloc[0]
            base_rate = city_row["annual_appreciation_pct"] / 100
            adj_rate  = _adjusted_rate_for_property(
                base_rate,
                float(result.get("locality_price_pct_rank", 0.5)),
                float(result.get("amenity_score", 50.0)),
            )
        else:
            adj_rate = adj_pct / 100

        city_base_rate = (
            market_stats.loc[
                market_stats["city"] == city,
                "annual_appreciation_pct",
            ].iloc[0]
            / 100
        )

        # ── Horizon Metrics ────────────────────────────────────────────────
        section_header("Horizon Projections", "Compound growth applied to base price")

        m1, m2, m3, m4 = st.columns(4)

        y1 = base_price * (1 + adj_rate) ** 1
        y3 = base_price * (1 + adj_rate) ** 3
        y5 = base_price * (1 + adj_rate) ** 5
        y10 = base_price * (1 + adj_rate) ** 10

        with m1:
            st.metric(
                "Year 1",
                _fmt_lakhs(y1),
                delta=f"+{(y1/base_price - 1)*100:.1f}%",
            )
        with m2:
            st.metric(
                "Year 3",
                _fmt_lakhs(y3),
                delta=f"+{(y3/base_price - 1)*100:.1f}%",
            )
        with m3:
            st.metric(
                "Year 5",
                _fmt_lakhs(y5),
                delta=f"+{(y5/base_price - 1)*100:.1f}%",
            )
        with m4:
            st.metric(
                "Year 10",
                _fmt_lakhs(y10),
                delta=f"+{(y10/base_price - 1)*100:.1f}%",
            )

        # ── Main Forecast Chart — 10 years ─────────────────────────────────
        section_header("10-Year Trajectory", "Property vs city baseline")

        years_range = list(range(0, 11))
        prop_curve  = _project_price(base_price, adj_rate, 10)
        city_curve  = _project_price(base_price, city_base_rate, 10)

        fig_traj = go.Figure()

        # City baseline (dashed)
        fig_traj.add_trace(go.Scatter(
            x=years_range,
            y=city_curve,
            mode="lines",
            name=f"{city} baseline ({city_base_rate*100:.1f}%/yr)",
            line=dict(color=COLORS["text_muted"], width=2, dash="dash"),
            hovertemplate=(
                f"<b>{city} baseline</b><br>"
                f"Year %{{x}}<br>%{{y:,.0f}}<extra></extra>"
            ),
        ))

        # Property projection (solid, filled)
        fig_traj.add_trace(go.Scatter(
            x=years_range,
            y=prop_curve,
            mode="lines+markers",
            name=f"This property ({adj_rate*100:.1f}%/yr)",
            line=dict(color=COLORS["primary"], width=3),
            marker=dict(size=8),
            fill="tonexty",
            fillcolor=hex_to_rgba(COLORS["primary"], 0.12),
            hovertemplate=(
                f"<b>This property</b><br>"
                f"Year %{{x}}<br>%{{y:,.0f}}<extra></extra>"
            ),
        ))

        # Anchor at today's price
        fig_traj.add_hline(
            y=base_price,
            line_dash="dot",
            line_color=COLORS["border_dark"],
            annotation_text="Today",
            annotation_position="bottom right",
        )

        fig_traj.update_layout(
            title="Projected Value Over 10 Years",
            xaxis_title="Years from today",
            yaxis_title="Projected Value (₹)",
            height=430,
            hovermode="x unified",
            legend=dict(
                orientation="h",
                yanchor="bottom", y=1.02,
                xanchor="right",  x=1,
            ),
        )
        st.plotly_chart(apply_theme(fig_traj), use_container_width=True)

        # ── Growth Rate Breakdown ──────────────────────────────────────────
        section_header(
            "Effective Growth Rate",
            "How locality quality and amenities modify the city's base rate",
        )

        gcol1, gcol2 = st.columns([2, 1])

        with gcol1:
            # Waterfall-style breakdown
            base_pct_pt      = city_base_rate * 100
            adj_pct_pt       = adj_rate * 100
            locality_bump_pt = (adj_rate - city_base_rate) * 100

            fig_break = go.Figure(go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "total"],
                x=[f"{city} base", "Locality + Amenity adj.", "This property"],
                y=[base_pct_pt, locality_bump_pt, adj_pct_pt],
                connector=dict(line=dict(color=COLORS["border_dark"], width=1)),
                increasing=dict(marker_color=COLORS["success"]),
                decreasing=dict(marker_color=COLORS["danger"]),
                totals=dict(marker_color=COLORS["primary"]),
                text=[
                    f"{base_pct_pt:.2f}%",
                    f"{locality_bump_pt:+.2f}%",
                    f"{adj_pct_pt:.2f}%",
                ],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>%{y:.2f}%<extra></extra>",
            ))
            fig_break.update_layout(
                title="Effective Annual Growth Rate",
                yaxis_title="Annual Rate (%)",
                height=340,
                showlegend=False,
            )
            st.plotly_chart(apply_theme(fig_break), use_container_width=True)

        with gcol2:
            st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)

            direction = "faster" if adj_rate > city_base_rate else "slower"
            gap_pp = abs((adj_rate - city_base_rate) * 100)

            info_card(
                "Effective Rate",
                f"{adj_rate*100:.2f}%/yr",
                f"{gap_pp:.2f}pp {direction} than {city} avg",
            )
            info_card(
                "Locality Rank",
                f"{float(result.get('locality_price_pct_rank', 0.5)) * 100:.0f}th pct",
                "Percentile within city",
            )
            info_card(
                "Amenity Score",
                f"{float(result.get('amenity_score', 50)):.0f}/100",
                "Higher = more amenities present",
            )

        # ── Rental Income Table ────────────────────────────────────────────
        section_header(
            "Rental Income Projection",
            "Cumulative rental income assuming rent grows with property value",
        )

        rental_rows = []
        for years in [1, 3, 5, 10]:
            future_val = base_price * (1 + adj_rate) ** years
            # Cumulative rental (annuity with growth)
            rental_yield = market_stats.loc[
                market_stats["city"] == city, "rental_yield_pct"
            ].iloc[0] / 100

            if adj_rate > 0:
                cum_rental = base_price * rental_yield * (
                    ((1 + adj_rate) ** years - 1) / adj_rate
                )
            else:
                cum_rental = base_price * rental_yield * years

            total_return = (future_val + cum_rental - base_price) / base_price * 100

            rental_rows.append({
                "Horizon":         f"Year {years}",
                "Property Value":  _fmt_lakhs(future_val),
                "Capital Gain":    _fmt_lakhs(future_val - base_price),
                "Cum. Rental":     _fmt_lakhs(cum_rental),
                "Total Return":    f"+{total_return:.1f}%",
            })

        rental_df = pd.DataFrame(rental_rows)
        st.dataframe(rental_df, use_container_width=True, hide_index=True)

        st.markdown(
            f"<p style='color: {COLORS['text_muted']}; font-size: 0.8rem;'>"
            f"Rental yield used: "
            f"<b style='color: {COLORS['text_primary']}'>"
            f"{market_stats.loc[market_stats['city']==city, 'rental_yield_pct'].iloc[0]:.1f}%/yr</b>. "
            f"Total return = capital gain + cumulative rent, "
            f"assuming rent grows in line with property value."
            f"</p>",
            unsafe_allow_html=True,
        )

        # ── Assumptions & Caveats ──────────────────────────────────────────
        st.markdown(
            f"""
            <div style="background: {COLORS['warning_light']};
                        border: 1px solid {COLORS['warning']};
                        border-radius: 12px; padding: 1rem 1.25rem;
                        margin-top: 1rem;">
                <div style="font-size: 0.75rem; font-weight: 700;
                            color: {COLORS['warning']}; text-transform: uppercase;
                            letter-spacing: 0.05em;">
                    Forecast Assumptions
                </div>
                <p style="color: {COLORS['text_primary']}; font-size: 0.85rem;
                          margin-top: 0.5rem; line-height: 1.6;">
                    • Steady compound growth — real markets have cycles, corrections,
                      and rallies.<br>
                    • City base rates are historical averages, not guaranteed future returns.<br>
                    • No adjustment for property age, maintenance, or macroeconomic events.<br>
                    • Rental figures assume 100% occupancy and rent that tracks appreciation.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


    # ══════════════════════════════════════════════════════════════════════
    # SUB-TAB: REAL PROPERTY
    # ══════════════════════════════════════════════════════════════════════
    with sub_tab_real:

        st.markdown(
            f"<p style='color: {COLORS['text_secondary']}; margin: 1rem 0;'>"
            f"Pick from our {len(df_all):,}-property database. Click any row for full forecast."
            f"</p>",
            unsafe_allow_html=True,
        )

        # Inline filters
        filters = property_filter_inline(key_prefix="forecast_real")
        filtered = apply_filters(df_all, filters)

        st.markdown(
            f"<p style='color: {COLORS['text_muted']}; font-size: 0.875rem;'>"
            f"Showing <b style='color: {COLORS['text_primary']}'>{len(filtered):,}</b> "
            f"properties matching your filters."
            f"</p>",
            unsafe_allow_html=True,
        )

        selected_idx = render_property_table(filtered, key="forecast_real_table")

        if selected_idx is not None:
            divider()

            property_row = filtered.iloc[selected_idx]

            with st.spinner("Running forecast analysis..."):
                try:
                    result = predict_existing_property(property_row, model, preprocessor)

                    render_forecast_panel(
                        base_price=float(property_row["listed_price"]),
                        city=str(property_row["city"]),
                        locality=str(property_row["locality"]),
                        area_sqft=float(property_row["area_sqft"]),
                        bhk=float(property_row["bhk"]),
                        result=result,
                        header_label="Selected Property Forecast",
                    )

                except Exception as e:
                    st.error(f"Forecast failed: {e}")
                    st.exception(e)
        else:
            st.info("Click any row above to see the 10-year forecast.")

    # ══════════════════════════════════════════════════════════════════════
    # SUB-TAB: CUSTOM PROPERTY
    # ══════════════════════════════════════════════════════════════════════
    with sub_tab_custom:

        st.markdown(
            f"<p style='color: {COLORS['text_secondary']}; margin: 1rem 0;'>"
            f"Enter property specs to see a custom forecast. "
            f"Uses the AI-predicted current value as the starting point."
            f"</p>",
            unsafe_allow_html=True,
        )

        with st.form("custom_forecast_form"):
            st.markdown("### Property Details")

            fc1, fc2, fc3 = st.columns(3)

            with fc1:
                city_c = st.selectbox("City", CITIES, key="fc_city")

            with fc2:
                localities_c = get_localities_for_city(city_c)
                locality_c = st.selectbox(
                    "Locality",
                    localities_c,
                    key="fc_locality",
                )

            with fc3:
                bhk_c = st.selectbox("BHK", BHK_OPTIONS, index=1, key="fc_bhk")

            fca, fcb = st.columns(2)
            with fca:
                area_c = st.number_input(
                    "Area (sqft)",
                    min_value=200, max_value=15000, value=1200, step=50,
                    key="fc_area",
                )
            with fcb:
                st.markdown("<div style='margin-top: 1.75rem;'></div>", unsafe_allow_html=True)
                parking_c = st.checkbox("Parking", value=True, key="fc_parking")

            st.markdown("### Amenities")
            amen_cols = st.columns(5)
            amenity_values_c = {}
            for i, (key, label) in enumerate(AMENITY_OPTIONS):
                with amen_cols[i % 5]:
                    amenity_values_c[key] = st.checkbox(label, key=f"fc_{key}")

            submitted_c = st.form_submit_button(
                "Generate Forecast",
                use_container_width=False,
            )

        if submitted_c:
            inputs = {
                "city":       city_c,
                "locality":   locality_c,
                "bhk":        float(bhk_c),
                "area_sqft":  float(area_c),
                "parking":    parking_c,
                **amenity_values_c,
            }

            with st.spinner("Predicting current value & building forecast..."):
                try:
                    result = predict_custom_property(
                        inputs, market_stats, loc_stats, model, preprocessor,
                    )

                    divider()

                    predicted_now = float(result.get("predicted_price", 0))

                    render_forecast_panel(
                        base_price=predicted_now,
                        city=city_c,
                        locality=locality_c,
                        area_sqft=float(area_c),
                        bhk=float(bhk_c),
                        result=result,
                        header_label="Custom Property Forecast (AI-Predicted Base)",
                    )

                    # Extra note for custom mode
                    st.markdown(
                        f"""
                        <div style="background: {COLORS['info_light']};
                                    border: 1px solid {COLORS['info']};
                                    border-radius: 12px; padding: 1rem 1.25rem;
                                    margin-top: 1rem;">
                            <p style="color: {COLORS['text_primary']}; font-size: 0.85rem;
                                      margin: 0; line-height: 1.6;">
                                <b style="color: {COLORS['info']};">Note:</b>
                                Since this is a custom property, we used the
                                AI model's predicted value
                                (<b>{_fmt_lakhs(predicted_now)}</b>)
                                as the starting point for all future projections.
                                Actual market pricing may vary.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                except Exception as e:
                    st.error(f"Forecast failed: {e}")
                    st.exception(e)
        else:
            st.info("Fill in the property details above and click **Generate Forecast**.")