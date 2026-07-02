"""
7_EDA_Dashboard.py
───────────────────
Exploratory Data Analysis Dashboard
4 tabs:
  1. Overview        — dataset KPIs + city summary table
  2. Price Analysis  — price distribution, price by city/BHK, PPSF heatmap
  3. Location Intel  — top localities, city comparison, area vs price scatter
  4. Property Mix    — BHK distribution, property type/furnishing, amenity coverage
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
import plotly.express as px

from app.theme import inject_css, COLORS
from app.theme.styles import PLOTLY_LAYOUT
from app.utils.loaders import load_properties, load_market_stats, load_locality_stats
from app.utils.formatting import format_inr, format_pct
from app.components import divider, section_header, info_card, apply_theme
from app.services.analytics_service import (
    city_summary,
    top_localities_by_value,
    price_distribution_stats,
)


# ── Page Config ───────────────────────────────────────────────────────────
st.set_page_config(page_title="EDA Dashboard", layout="wide")
inject_css(st)


# ── Cached Resources ──────────────────────────────────────────────────────
df_all       = load_properties()
market_stats = load_market_stats()
loc_stats    = load_locality_stats()


# ── Helpers ───────────────────────────────────────────────────────────────
def _apply_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(**PLOTLY_LAYOUT)
    return fig


def _price_in_lakhs(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with listed_price converted to Lakhs for display."""
    out = df.copy()
    out["price_lakhs"] = out["listed_price"] / 1e5
    return out


def _fmt_lakhs(val: float) -> str:
    if val >= 100:
        return f"₹{val/100:.2f} Cr"
    return f"₹{val:.1f} L"


# ─────────────────────────────────────────────────────────────────────────
# PAGE HEADER
# ─────────────────────────────────────────────────────────────────────────
st.title("EDA Dashboard")
st.markdown(
    f"<p style='color:{COLORS['text_secondary']};font-size:1rem;'>"
    f"Exploratory analysis of {len(df_all):,} property listings across "
    f"7 major Indian cities — distributions, correlations, and location intelligence."
    f"</p>",
    unsafe_allow_html=True,
)

divider()


# ─────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "Overview",
    "Price Analysis",
    "Location Intel",
    "Property Mix",
])


# ══════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════
with tab1:

    # ── Top KPIs ──────────────────────────────────────────────────────────
    section_header("Dataset at a Glance")

    k1, k2, k3, k4, k5 = st.columns(5)

    with k1:
        st.metric("Total Listings", f"{len(df_all):,}")
    with k2:
        st.metric("Cities Covered", df_all["city"].nunique())
    with k3:
        st.metric("Unique Localities", f"{df_all['locality'].nunique():,}")
    with k4:
        med = df_all["listed_price"].median() / 1e5
        st.metric("Median Price", _fmt_lakhs(med))
    with k5:
        med_ppsf = df_all["price_per_sqft"].median()
        st.metric("Median PPSF", f"₹{med_ppsf:,.0f}")

    divider()

    # ── City Summary Table ────────────────────────────────────────────────
    section_header("City Summary")
    st.markdown(
        f"<p class='section-subtitle'>"
        f"Key statistics per city — sorted by median price descending."
        f"</p>",
        unsafe_allow_html=True,
    )

    summary = city_summary(df_all)
    summary_sorted = summary.sort_values("median_price", ascending=False)

    # Format for display
    display_summary = pd.DataFrame({
        "City":          summary_sorted["city"],
        "Listings":      summary_sorted["listings"].apply(lambda x: f"{x:,}"),
        "Median Price":  summary_sorted["median_price"].apply(
                             lambda x: _fmt_lakhs(x / 1e5)),
        "Median PPSF":   summary_sorted["median_ppsf"].apply(
                             lambda x: f"₹{x:,.0f}"),
        "Median Area":   summary_sorted["median_area"].apply(
                             lambda x: f"{x:,.0f} sqft"),
        "Median BHK":    summary_sorted["median_bhk"].apply(
                             lambda x: f"{x:.0f} BHK"),
    })

    st.dataframe(display_summary, use_container_width=True, hide_index=True)

    divider()

    # ── Listings by City bar chart ─────────────────────────────────────────
    section_header("Listing Distribution by City")

    city_counts = (
        df_all["city"].value_counts()
        .reset_index()
        .rename(columns={"index": "city", "count": "listings"})
    )
    # Defensive: handle both pandas naming conventions
    if "city" not in city_counts.columns:
        city_counts.columns = ["city", "listings"]

    fig_city_count = go.Figure(go.Bar(
        x=city_counts["city"],
        y=city_counts["listings"],
        marker_color=COLORS["primary"],
        hovertemplate="%{x}<br>%{y:,} listings<extra></extra>",
    ))
    fig_city_count.update_layout(
        title="Number of Listings per City",
        xaxis_title="City",
        yaxis_title="Listings",
        height=380,
    )
    _apply_theme(fig_city_count)
    st.plotly_chart(fig_city_count, use_container_width=True)

    # ── Market Stats Table ─────────────────────────────────────────────────
    divider()
    section_header("City-Level Market Indicators")
    st.markdown(
        f"<p class='section-subtitle'>"
        f"Government and industry-sourced city indicators used as features "
        f"in the ML model."
        f"</p>",
        unsafe_allow_html=True,
    )

    ms_display = market_stats.copy()
    # Rename for display if needed
    rename_map = {
        "crime_index":             "Crime Index",
        "population_density":      "Pop. Density",
        "annual_appreciation_pct": "Annual Appr %",
        "rental_yield_pct":        "Rental Yield %",
        "market_volatility":       "Market Volatility",
        "growth_score":            "Growth Score",
        "infrastructure_score":    "Infra Score",
        "city":                    "City",
    }
    ms_display = ms_display.rename(columns=rename_map)
    st.dataframe(ms_display, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════
# TAB 2 — PRICE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════
with tab2:

    df_l = _price_in_lakhs(df_all)

    # ── Price Distribution Histogram ───────────────────────────────────────
    section_header("Price Distribution")
    st.markdown(
        f"<p class='section-subtitle'>"
        f"Distribution of listed prices across all 7 cities. "
        f"Capped at ₹5 Crore for readability (removes <1% extreme outliers)."
        f"</p>",
        unsafe_allow_html=True,
    )

    cap = 500   # Lakhs = 5 Crore
    df_capped = df_l[df_l["price_lakhs"] <= cap]

    p_col1, p_col2 = st.columns([3, 1])

    with p_col1:
        fig_hist = go.Figure(go.Histogram(
            x=df_capped["price_lakhs"],
            nbinsx=80,
            marker_color=COLORS["primary"],
            opacity=0.85,
            hovertemplate="₹%{x:.0f}L range<br>%{y:,} properties<extra></extra>",
        ))
        fig_hist.update_layout(
            title="Price Distribution (₹ Lakhs)",
            xaxis_title="Price (₹ Lakhs)",
            yaxis_title="Number of Properties",
            height=400,
        )
        _apply_theme(fig_hist)
        st.plotly_chart(fig_hist, use_container_width=True)

    with p_col2:
        st.markdown("<div style='margin-top:1.5rem'></div>", unsafe_allow_html=True)
        stats = price_distribution_stats(df_all)
        info_card("Mean Price",   _fmt_lakhs(stats["mean"]   / 1e5))
        info_card("Median Price", _fmt_lakhs(stats["median"] / 1e5))
        info_card("25th Pctile",  _fmt_lakhs(stats["p25"]    / 1e5))
        info_card("75th Pctile",  _fmt_lakhs(stats["p75"]    / 1e5))
        info_card("95th Pctile",  _fmt_lakhs(stats["p95"]    / 1e5))

    divider()

    # ── Price by City — Box Plot ───────────────────────────────────────────
    section_header("Price Distribution by City")
    st.markdown(
        f"<p class='section-subtitle'>"
        f"Median, spread, and outliers per city. "
        f"Capped at ₹3 Crore (₹300L) for box clarity."
        f"</p>",
        unsafe_allow_html=True,
    )

    city_order = (
        df_l.groupby("city")["price_lakhs"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    df_box = df_l[df_l["price_lakhs"] <= 300]

    fig_box = go.Figure()
    for i, city in enumerate(city_order):
        city_data = df_box[df_box["city"] == city]["price_lakhs"]
        fig_box.add_trace(go.Box(
            y=city_data,
            name=city,
            marker_color=PLOTLY_LAYOUT["colorway"][i % len(PLOTLY_LAYOUT["colorway"])],
            boxmean=True,
            hovertemplate=f"{city}<br>₹%{{y:.0f}}L<extra></extra>",
        ))

    fig_box.update_layout(
        title="Price Distribution by City (₹ Lakhs, capped ₹3Cr)",
        yaxis_title="Price (₹ Lakhs)",
        xaxis_title="City",
        height=430,
        showlegend=False,
    )
    _apply_theme(fig_box)
    st.plotly_chart(fig_box, use_container_width=True)

    divider()

    # ── Price by BHK ──────────────────────────────────────────────────────
    section_header("Median Price by BHK")

    b_col1, b_col2 = st.columns(2)

    with b_col1:
        # Median price per BHK across all cities
        bhk_med = (
            df_l.groupby("bhk")["price_lakhs"]
            .median()
            .reset_index()
            .sort_values("bhk")
        )
        bhk_med = bhk_med[bhk_med["bhk"] <= 6]   # cap at 6 BHK

        fig_bhk = go.Figure(go.Bar(
            x=bhk_med["bhk"].astype(str) + " BHK",
            y=bhk_med["price_lakhs"],
            marker_color=COLORS["primary"],
            hovertemplate="%{x}<br>Median ₹%{y:.0f}L<extra></extra>",
        ))
        fig_bhk.update_layout(
            title="Median Price by BHK (All Cities)",
            xaxis_title="BHK",
            yaxis_title="Median Price (₹ Lakhs)",
            height=360,
        )
        _apply_theme(fig_bhk)
        st.plotly_chart(fig_bhk, use_container_width=True)

    with b_col2:
        # BHK × City heatmap of median price
        heat_data = (
            df_l[df_l["bhk"] <= 5]
            .groupby(["city", "bhk"])["price_lakhs"]
            .median()
            .reset_index()
            .pivot(index="city", columns="bhk", values="price_lakhs")
            .reindex(city_order)
        )

        fig_heat = go.Figure(go.Heatmap(
            z=heat_data.values,
            x=[f"{c} BHK" for c in heat_data.columns],
            y=heat_data.index.tolist(),
            colorscale=[
                [0.0,  COLORS["primary_light"]],
                [0.5,  COLORS["primary"]],
                [1.0,  COLORS["primary_dark"]],
            ],
            hovertemplate="%{y} — %{x}<br>Median ₹%{z:.0f}L<extra></extra>",
            colorbar=dict(title="₹ Lakhs", ticksuffix="L"),
        ))
        fig_heat.update_layout(
            title="Median Price Heatmap: City × BHK",
            height=360,
        )
        _apply_theme(fig_heat)
        st.plotly_chart(fig_heat, use_container_width=True)

    divider()

    # ── Area vs Price Scatter ─────────────────────────────────────────────
    section_header("Area vs Price")
    st.markdown(
        f"<p class='section-subtitle'>"
        f"Scatter plot showing the area–price relationship per city. "
        f"Capped at 5,000 sqft / ₹5Cr for readability."
        f"</p>",
        unsafe_allow_html=True,
    )

    df_scatter = df_l[
        (df_l["area_sqft"] <= 5000) &
        (df_l["price_lakhs"] <= 500)
    ].copy()

    # Sample for performance (max 5,000 points)
    if len(df_scatter) > 5000:
        df_scatter = df_scatter.sample(5000, random_state=42)

    fig_scatter = go.Figure()
    for i, city in enumerate(city_order):
        cdf = df_scatter[df_scatter["city"] == city]
        fig_scatter.add_trace(go.Scatter(
            x=cdf["area_sqft"],
            y=cdf["price_lakhs"],
            mode="markers",
            name=city,
            marker=dict(
                size=5,
                color=PLOTLY_LAYOUT["colorway"][i % len(PLOTLY_LAYOUT["colorway"])],
                opacity=0.55,
            ),
            hovertemplate=(
                f"{city}<br>"
                f"Area: %{{x:,}} sqft<br>"
                f"Price: ₹%{{y:.0f}}L<extra></extra>"
            ),
        ))

    fig_scatter.update_layout(
        title="Area vs Price (sampled 5,000 points)",
        xaxis_title="Area (sqft)",
        yaxis_title="Price (₹ Lakhs)",
        height=450,
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="right",  x=1,
        ),
    )
    _apply_theme(fig_scatter)
    st.plotly_chart(fig_scatter, use_container_width=True)

    divider()

    # ── Correlation Matrix ────────────────────────────────────────────────
    section_header("Correlation Matrix")
    st.markdown(
        f"<p class='section-subtitle'>"
        f"Pearson correlation between key numeric features. "
        f"Darker blue = stronger positive correlation."
        f"</p>",
        unsafe_allow_html=True,
    )

    corr_cols = [
        "listed_price", "area_sqft", "bhk", "price_per_sqft",
        "area_per_bhk", "listing_density", "locality_price_pct_rank",
        "amenity_score", "annual_appreciation_pct", "rental_yield_pct",
        "crime_index", "infrastructure_score", "growth_score",
        "market_volatility",
    ]
    # Keep only cols that exist
    corr_cols = [c for c in corr_cols if c in df_all.columns]
    corr_df = df_all[corr_cols].copy().apply(pd.to_numeric, errors="coerce")
    corr_matrix = corr_df.corr().round(2)

    fig_corr = go.Figure(go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns.tolist(),
        y=corr_matrix.index.tolist(),
        colorscale=[
            [0.0,  COLORS["danger"]],
            [0.5,  COLORS["bg"]],
            [1.0,  COLORS["primary"]],
        ],
        zmin=-1, zmax=1,
        hovertemplate="%{x} × %{y}<br>r = %{z:.2f}<extra></extra>",
        colorbar=dict(title="r", tickvals=[-1, -0.5, 0, 0.5, 1]),
        text=corr_matrix.values.round(2),
        texttemplate="%{text}",
        textfont=dict(size=9),
    ))
    fig_corr.update_layout(
        title="Pearson Correlation Matrix",
        height=520,
        xaxis=dict(tickangle=-40),
    )
    _apply_theme(fig_corr)
    st.plotly_chart(fig_corr, use_container_width=True)

    # Key insight callout
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-card-title">Key Correlations</div>
            <p style="color:{COLORS['text_primary']};font-size:0.9rem;
                      margin-top:0.5rem;line-height:1.7;">
                <b>Area → Price (r ≈ 0.55):</b> Strongest driver of listed price — 
                larger properties cost more.<br>
                <b>BHK → Area (r ≈ 0.72):</b> BHK and area are highly collinear — 
                more bedrooms = more space.<br>
                <b>Locality Rank → PPSF (r ≈ 0.60):</b> Premium localities command 
                significantly higher per-sqft prices.<br>
                <b>Crime → Price (r ≈ −0.25):</b> Higher crime indices weakly 
                suppress property values at the city level.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════
# TAB 3 — LOCATION INTEL
# ══════════════════════════════════════════════════════════════════════════
with tab3:

    section_header("Top Localities by Price")
    st.markdown(
        f"<p class='section-subtitle'>"
        f"Select a city to see its highest-value localities by median PPSF."
        f"</p>",
        unsafe_allow_html=True,
    )

    # City selector — inline, not sidebar
    loc_city = st.selectbox(
        "Select City",
        sorted(df_all["city"].unique().tolist()),
        key="eda_loc_city",
    )
    top_n = st.slider("Top N localities", min_value=5, max_value=20, value=10, step=5,
                      key="eda_top_n")

    top_locs = top_localities_by_value(df_all, loc_city, top_n)
    top_locs_sorted = top_locs.sort_values("median_ppsf", ascending=True)

    lc1, lc2 = st.columns([3, 2])

    with lc1:
        fig_locs = go.Figure(go.Bar(
            x=top_locs_sorted["median_ppsf"],
            y=top_locs_sorted["locality"],
            orientation="h",
            marker_color=COLORS["primary"],
            hovertemplate=(
                "%{y}<br>"
                "Median PPSF: ₹%{x:,.0f}<extra></extra>"
            ),
        ))
        fig_locs.update_layout(
            title=f"Top {top_n} Localities in {loc_city} by Median PPSF",
            xaxis_title="Median Price Per Sqft (₹)",
            yaxis_title="",
            height=max(350, top_n * 35),
        )
        _apply_theme(fig_locs)
        st.plotly_chart(fig_locs, use_container_width=True)

    with lc2:
        st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)
        # Table of top localities
        display_locs = top_locs.sort_values("median_ppsf", ascending=False).copy()
        display_locs["median_price_fmt"] = display_locs["median_price"].apply(
            lambda x: _fmt_lakhs(x / 1e5)
        )
        display_locs["median_ppsf_fmt"] = display_locs["median_ppsf"].apply(
            lambda x: f"₹{x:,.0f}"
        )
        st.dataframe(
            display_locs[["locality", "listings", "median_price_fmt", "median_ppsf_fmt"]]
            .rename(columns={
                "locality":         "Locality",
                "listings":         "Listings",
                "median_price_fmt": "Median Price",
                "median_ppsf_fmt":  "Median PPSF",
            }),
            use_container_width=True,
            hide_index=True,
        )

    divider()

    # ── City Comparison Radar ──────────────────────────────────────────────
    section_header("City Comparison")
    st.markdown(
        f"<p class='section-subtitle'>"
        f"Compare cities across 5 normalized dimensions."
        f"</p>",
        unsafe_allow_html=True,
    )

    radar_cols = {
        "growth_score":            "Growth Score",
        "infrastructure_score":    "Infra Score",
        "rental_yield_pct":        "Rental Yield",
        "annual_appreciation_pct": "Appreciation",
        "market_volatility":       "Market Volatility",
    }

    # Normalize each dimension 0–100
    ms_norm = market_stats.copy()
    for col in radar_cols.keys():
        if col in ms_norm.columns:
            col_min = ms_norm[col].min()
            col_max = ms_norm[col].max()
            if col_max > col_min:
                ms_norm[col] = (
                    (ms_norm[col] - col_min) / (col_max - col_min) * 100
                ).round(1)

    dims = list(radar_cols.keys())
    dim_labels = list(radar_cols.values())

    fig_radar = go.Figure()
    for i, row in ms_norm.iterrows():
        city_name = row["city"]
        values = [row[d] for d in dims if d in row.index]
        # Close the polygon
        values_closed = values + [values[0]]
        labels_closed = dim_labels + [dim_labels[0]]

        fig_radar.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=labels_closed,
            fill="toself",
            name=city_name,
            opacity=0.65,
            line=dict(width=2),
        ))

    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(size=9),
                gridcolor=COLORS["border"],
            ),
            angularaxis=dict(
                tickfont=dict(size=11),
                gridcolor=COLORS["border"],
            ),
            bgcolor=COLORS["bg"],
        ),
        title="City Profile Radar (Normalized 0–100)",
        height=500,
        legend=dict(
            orientation="h",
            yanchor="bottom", y=-0.15,
            xanchor="center", x=0.5,
        ),
        paper_bgcolor=COLORS["bg"],
        font=PLOTLY_LAYOUT["font"],
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    divider()

    # ── PPSF Comparison across cities ─────────────────────────────────────
    section_header("Median PPSF by City")
    st.markdown(
        f"<p class='section-subtitle'>"
        f"How much does one square foot cost in each city?"
        f"</p>",
        unsafe_allow_html=True,
    )

    ppsf_city = (
        df_all.groupby("city")["price_per_sqft"]
        .median()
        .reset_index()
        .sort_values("price_per_sqft", ascending=False)
    )

    fig_ppsf = go.Figure(go.Bar(
        x=ppsf_city["city"],
        y=ppsf_city["price_per_sqft"],
        marker_color=[
            PLOTLY_LAYOUT["colorway"][i % len(PLOTLY_LAYOUT["colorway"])]
            for i in range(len(ppsf_city))
        ],
        hovertemplate="%{x}<br>₹%{y:,.0f}/sqft<extra></extra>",
        text=ppsf_city["price_per_sqft"].apply(lambda x: f"₹{x:,.0f}"),
        textposition="outside",
    ))
    fig_ppsf.update_layout(
        title="Median Price Per Sqft by City",
        xaxis_title="City",
        yaxis_title="₹ per sqft",
        height=380,
    )
    _apply_theme(fig_ppsf)
    st.plotly_chart(fig_ppsf, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# TAB 4 — PROPERTY MIX
# ══════════════════════════════════════════════════════════════════════════
with tab4:

    # ── BHK Distribution ──────────────────────────────────────────────────
    section_header("BHK Distribution")

    bhk_col1, bhk_col2 = st.columns(2)

    with bhk_col1:
        # Overall BHK pie
        bhk_counts = (
            df_all["bhk"]
            .clip(upper=5)
            .astype(int)
            .value_counts()
            .sort_index()
            .reset_index()
        )
        bhk_counts.columns = ["bhk", "count"]
        bhk_counts["label"] = bhk_counts["bhk"].astype(str) + " BHK"

        fig_pie = go.Figure(go.Pie(
            labels=bhk_counts["label"],
            values=bhk_counts["count"],
            hole=0.45,
            marker=dict(colors=PLOTLY_LAYOUT["colorway"][:len(bhk_counts)]),
            hovertemplate="%{label}<br>%{value:,} listings (%{percent})<extra></extra>",
            textinfo="label+percent",
            textfont=dict(size=12),
        ))
        fig_pie.update_layout(
            title="BHK Share (All Cities)",
            height=380,
            showlegend=False,
            paper_bgcolor=COLORS["bg"],
            font=PLOTLY_LAYOUT["font"],
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with bhk_col2:
        # BHK × City stacked bar
        bhk_city = (
            df_all[df_all["bhk"] <= 5]
            .groupby(["city", "bhk"])
            .size()
            .reset_index(name="count")
        )
        bhk_city["bhk_label"] = bhk_city["bhk"].astype(str) + " BHK"

        fig_stack = go.Figure()
        for i, bhk_val in enumerate(sorted(bhk_city["bhk"].unique())):
            sub = bhk_city[bhk_city["bhk"] == bhk_val]
            fig_stack.add_trace(go.Bar(
                x=sub["city"],
                y=sub["count"],
                name=f"{bhk_val} BHK",
                marker_color=PLOTLY_LAYOUT["colorway"][i % len(PLOTLY_LAYOUT["colorway"])],
                hovertemplate=f"{bhk_val} BHK in %{{x}}<br>%{{y:,}} listings<extra></extra>",
            ))

        fig_stack.update_layout(
            barmode="stack",
            title="BHK Breakdown per City",
            xaxis_title="City",
            yaxis_title="Listings",
            height=380,
            legend=dict(
                orientation="h",
                yanchor="bottom", y=1.02,
                xanchor="right",  x=1,
            ),
        )
        _apply_theme(fig_stack)
        st.plotly_chart(fig_stack, use_container_width=True)

    divider()

    # ── Area Category Distribution ─────────────────────────────────────────
    section_header("Area Category Distribution")

    if "area_category" in df_all.columns:
        area_cat_order = ["Small", "Medium", "Large", "XLarge"]
        area_counts = (
            df_all["area_category"]
            .astype(str)
            .value_counts()
            .reindex(area_cat_order, fill_value=0)
            .reset_index()
        )
        area_counts.columns = ["category", "count"]

        ac1, ac2 = st.columns(2)

        with ac1:
            fig_area = go.Figure(go.Bar(
                x=area_counts["category"],
                y=area_counts["count"],
                marker_color=COLORS["primary"],
                hovertemplate="%{x}<br>%{y:,} listings<extra></extra>",
                text=area_counts["count"].apply(lambda x: f"{x:,}"),
                textposition="outside",
            ))
            fig_area.update_layout(
                title="Listings by Area Category",
                xaxis_title="Area Category",
                yaxis_title="Listings",
                height=350,
            )
            _apply_theme(fig_area)
            st.plotly_chart(fig_area, use_container_width=True)

        with ac2:
            # Area histogram
            df_area = df_all[df_all["area_sqft"] <= 4000].copy()
            fig_area_hist = go.Figure(go.Histogram(
                x=df_area["area_sqft"],
                nbinsx=60,
                marker_color=COLORS["info"],
                opacity=0.8,
                hovertemplate="%{x:,} sqft range<br>%{y:,} properties<extra></extra>",
            ))
            fig_area_hist.update_layout(
                title="Area Distribution (capped 4,000 sqft)",
                xaxis_title="Area (sqft)",
                yaxis_title="Count",
                height=350,
            )
            _apply_theme(fig_area_hist)
            st.plotly_chart(fig_area_hist, use_container_width=True)

    divider()

    # ── Amenity Coverage ──────────────────────────────────────────────────
    section_header("Amenity Coverage")
    st.markdown(
        f"<p class='section-subtitle'>"
        f"Amenity data is available for Ahmedabad (MagicBricks source). "
        f"Coverage shown for all 6,077 Ahmedabad listings."
        f"</p>",
        unsafe_allow_html=True,
    )

    amen_col_map = {
        "amen_gymnasium":           "Gymnasium",
        "amen_swimming_pool":       "Swimming Pool",
        "amen_clubhouse":           "Clubhouse",
        "amen_24x7_security":       "24×7 Security",
        "amen_lift_available":      "Lift",
        "amen_power_backup":        "Power Backup",
        "amen_landscaped_gardens":  "Landscaped Gardens",
        "amen_shopping_mall":       "Shopping Mall",
        "amen_hospital":            "Hospital Nearby",
        "amen_school":              "School Nearby",
    }

    amen_present = {k: v for k, v in amen_col_map.items() if k in df_all.columns}

    if amen_present:
        df_amen = df_all[df_all["city"] == "Ahmedabad"].copy()

        amen_pcts = []
        for col, label in amen_present.items():
            vals = pd.to_numeric(df_amen[col], errors="coerce")
            pct = vals.mean() * 100 if vals.notna().sum() > 0 else 0.0
            amen_pcts.append({"amenity": label, "pct": round(pct, 1)})

        amen_df = pd.DataFrame(amen_pcts).sort_values("pct", ascending=True)

        fig_amen = go.Figure(go.Bar(
            x=amen_df["pct"],
            y=amen_df["amenity"],
            orientation="h",
            marker_color=COLORS["success"],
            hovertemplate="%{y}<br>%{x:.1f}% of listings<extra></extra>",
            text=amen_df["pct"].apply(lambda x: f"{x:.0f}%"),
            textposition="outside",
        ))
        fig_amen.update_layout(
            title="Amenity Coverage in Ahmedabad (%)",
            xaxis_title="% of Listings",
            yaxis_title="",
            xaxis=dict(range=[0, 115]),
            height=420,
        )
        _apply_theme(fig_amen)
        st.plotly_chart(fig_amen, use_container_width=True)

        # Amenity score distribution
        if "amenity_score" in df_all.columns:
            df_amen_score = df_all[
                (df_all["city"] == "Ahmedabad") &
                (df_all["amenity_score"].notna())
            ]

            fig_ascore = go.Figure(go.Histogram(
                x=df_amen_score["amenity_score"],
                nbinsx=20,
                marker_color=COLORS["success"],
                opacity=0.8,
                hovertemplate="Score %{x:.0f}<br>%{y:,} properties<extra></extra>",
            ))
            fig_ascore.update_layout(
                title="Amenity Score Distribution (Ahmedabad)",
                xaxis_title="Amenity Score (0–100)",
                yaxis_title="Count",
                height=320,
            )
            _apply_theme(fig_ascore)
            st.plotly_chart(fig_ascore, use_container_width=True)

    else:
        st.info("Amenity columns not found in the dataset.")

    divider()

    # ── Property Type & Furnishing ─────────────────────────────────────────
    section_header("Property Type & Furnishing Status")
    st.markdown(
        f"<p class='section-subtitle'>"
        f"Available only for Ahmedabad (MagicBricks). "
        f"82.6% of total records have no property type / furnishing data."
        f"</p>",
        unsafe_allow_html=True,
    )

    pt_col1, pt_col2 = st.columns(2)

    with pt_col1:
        if "property_type" in df_all.columns:
            pt_counts = (
                df_all["property_type"]
                .dropna()
                .value_counts()
                .reset_index()
            )
            pt_counts.columns = ["property_type", "count"]

            if len(pt_counts) > 0:
                fig_pt = go.Figure(go.Bar(
                    x=pt_counts["count"],
                    y=pt_counts["property_type"],
                    orientation="h",
                    marker_color=COLORS["primary"],
                    hovertemplate="%{y}<br>%{x:,} listings<extra></extra>",
                    text=pt_counts["count"].apply(lambda x: f"{x:,}"),
                    textposition="outside",
                ))
                fig_pt.update_layout(
                    title="Property Type Distribution (Ahmedabad)",
                    xaxis_title="Listings",
                    yaxis_title="",
                    height=320,
                )
                _apply_theme(fig_pt)
                st.plotly_chart(fig_pt, use_container_width=True)
            else:
                st.info("No property type data available.")
        else:
            st.info("property_type column not in dataset.")

    with pt_col2:
        if "furnishing" in df_all.columns:
            furn_counts = (
                df_all["furnishing"]
                .dropna()
                .value_counts()
                .reset_index()
            )
            furn_counts.columns = ["furnishing", "count"]

            if len(furn_counts) > 0:
                fig_furn = go.Figure(go.Pie(
                    labels=furn_counts["furnishing"],
                    values=furn_counts["count"],
                    hole=0.45,
                    marker=dict(colors=PLOTLY_LAYOUT["colorway"][:len(furn_counts)]),
                    hovertemplate=(
                        "%{label}<br>%{value:,} listings (%{percent})<extra></extra>"
                    ),
                    textinfo="label+percent",
                    textfont=dict(size=12),
                ))
                fig_furn.update_layout(
                    title="Furnishing Status (Ahmedabad)",
                    height=320,
                    showlegend=False,
                    paper_bgcolor=COLORS["bg"],
                    font=PLOTLY_LAYOUT["font"],
                )
                st.plotly_chart(fig_furn, use_container_width=True)
            else:
                st.info("No furnishing data available.")
        else:
            st.info("furnishing column not in dataset.")

    # ── Dataset Coverage Note ──────────────────────────────────────────────
    divider()
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-card-title">Dataset Coverage Note</div>
            <p style="color:{COLORS['text_secondary']};font-size:0.875rem;
                      margin-top:0.5rem;line-height:1.7;">
                <b>Amenities, Property Type, Furnishing:</b> Available only for 
                Ahmedabad (MagicBricks source, 6,077 listings). The remaining 
                28,913 listings come from the metro cities Kaggle dataset which 
                does not include these fields.<br><br>
                <b>Market Stats:</b> Crime index, population density, appreciation 
                rate, and other city indicators are city-level constants sourced 
                from government and industry reports. They do not vary within a city.<br><br>
                <b>Future price forecasts</b> use a compound growth model 
                (city appreciation rate × locality adjustment), not a time-series model, 
                as the dataset is a cross-sectional snapshot with no historical timeline.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )