"""
Risk Analysis Page
──────────────────
Two tabs:
  1. Market Risk Overview — heatmap + distributions across cities/localities
  2. Locality Risk Explorer — navigate City → Locality → see risk profile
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
from app.utils.constants import CITIES
from app.utils.loaders import (
    load_properties, load_market_stats, load_locality_stats,
    get_localities_for_city,
)
from app.utils.formatting import format_inr, format_pct, format_area
from app.components import (
    divider, section_header, info_card, apply_theme,
)
from app.components.gauges import risk_gauge

from src.engines import calculate_risk_score


# ── Page Config ───────────────────────────────────────────────────────────
st.set_page_config(page_title="Risk Analysis", layout="wide")
inject_css(st)


# ── Helper: hex to rgba ───────────────────────────────────────────────────
def hex_to_rgba(hex_color: str, alpha: float = 0.2) -> str:
    """Convert #RRGGBB to rgba(r,g,b,alpha)."""
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ── Resources ─────────────────────────────────────────────────────────────
df_all       = load_properties()
market_stats = load_market_stats()
loc_stats    = load_locality_stats()


# ── Header ────────────────────────────────────────────────────────────────
st.title("Risk Analysis")
st.markdown(
    f"<p style='color: {COLORS['text_secondary']}; font-size: 1rem; "
    f"margin-bottom: 1.5rem;'>"
    f"Understand risk concentration across cities and localities. "
    f"Risk scores combine crime, market volatility, demand, growth, "
    f"and infrastructure."
    f"</p>",
    unsafe_allow_html=True,
)


# ════════════════════════════════════════════════════════════════════════════
# CACHED RISK COMPUTATION
# ════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner="Calculating risk scores...")
def compute_full_risk(_hash: int) -> pd.DataFrame:
    return calculate_risk_score(df_all)


df_risk = compute_full_risk(len(df_all))


# ════════════════════════════════════════════════════════════════════════════
# METHODOLOGY CARD
# ════════════════════════════════════════════════════════════════════════════
def render_methodology():
    st.markdown(
        f"""
        <div style="background: {COLORS['bg_secondary']}; 
                    border: 1px solid {COLORS['border']};
                    border-radius: 12px; padding: 1.25rem 1.5rem;
                    margin: 1rem 0;">
            <div style="font-size: 0.75rem; font-weight: 700;
                        color: {COLORS['text_muted']}; text-transform: uppercase;
                        letter-spacing: 0.05em; margin-bottom: 0.75rem;">
                Risk Score Methodology
            </div>
            <div style="display: grid; grid-template-columns: repeat(5, 1fr); 
                        gap: 1rem;">
                <div style="text-align: center;">
                    <div style="font-size: 1.5rem; font-weight: 800; 
                                color: {COLORS['primary']};">30%</div>
                    <div style="font-size: 0.8rem; color: {COLORS['text_primary']};
                                font-weight: 600; margin-top: 0.25rem;">Crime Index</div>
                    <div style="font-size: 0.7rem; color: {COLORS['text_muted']};">
                        Higher → riskier</div>
                </div>
                <div style="text-align: center;">
                    <div style="font-size: 1.5rem; font-weight: 800; 
                                color: {COLORS['primary']};">25%</div>
                    <div style="font-size: 0.8rem; color: {COLORS['text_primary']};
                                font-weight: 600; margin-top: 0.25rem;">Volatility</div>
                    <div style="font-size: 0.7rem; color: {COLORS['text_muted']};">
                        Price swings</div>
                </div>
                <div style="text-align: center;">
                    <div style="font-size: 1.5rem; font-weight: 800; 
                                color: {COLORS['primary']};">20%</div>
                    <div style="font-size: 0.8rem; color: {COLORS['text_primary']};
                                font-weight: 600; margin-top: 0.25rem;">Low Demand</div>
                    <div style="font-size: 0.7rem; color: {COLORS['text_muted']};">
                        Resale liquidity</div>
                </div>
                <div style="text-align: center;">
                    <div style="font-size: 1.5rem; font-weight: 800; 
                                color: {COLORS['primary']};">15%</div>
                    <div style="font-size: 0.8rem; color: {COLORS['text_primary']};
                                font-weight: 600; margin-top: 0.25rem;">Low Growth</div>
                    <div style="font-size: 0.7rem; color: {COLORS['text_muted']};">
                        Appreciation risk</div>
                </div>
                <div style="text-align: center;">
                    <div style="font-size: 1.5rem; font-weight: 800; 
                                color: {COLORS['primary']};">10%</div>
                    <div style="font-size: 0.8rem; color: {COLORS['text_primary']};
                                font-weight: 600; margin-top: 0.25rem;">Infrastructure</div>
                    <div style="font-size: 0.7rem; color: {COLORS['text_muted']};">
                        Depreciation risk</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ════════════════════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════════════════════
tab1, tab2 = st.tabs([
    "Market Risk Overview",
    "Locality Risk Explorer",
])


# ══════════════════════════════════════════════════════════════════════════
# TAB 1: MARKET RISK OVERVIEW
# ══════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown(
        f"<p style='color: {COLORS['text_secondary']}; margin: 1rem 0 1rem 0;'>"
        f"Risk concentration across all {len(df_all):,} properties in 7 cities."
        f"</p>",
        unsafe_allow_html=True,
    )
    
    render_methodology()
    
    # ── KPI Strip ──────────────────────────────────────────────────────────
    section_header("Risk at a Glance", "Aggregate metrics across the platform")
    
    avg_risk = df_risk["risk_score"].mean()
    low_pct = (df_risk["risk_category"] == "Low").mean() * 100
    med_pct = (df_risk["risk_category"] == "Medium").mean() * 100
    high_pct = (df_risk["risk_category"] == "High").mean() * 100
    
    k1, k2, k3, k4 = st.columns(4)
    with k1: st.metric("Avg Risk Score", f"{avg_risk:.1f}/100")
    with k2: st.metric("Low Risk", f"{low_pct:.1f}%")
    with k3: st.metric("Medium Risk", f"{med_pct:.1f}%")
    with k4: st.metric("High Risk", f"{high_pct:.1f}%")
    
    # ── City Risk Ranking ──────────────────────────────────────────────────
    section_header("City Risk Ranking", "Average risk score per city")
    
    city_risk = df_risk.groupby("city").agg(
        avg_risk=("risk_score", "mean"),
        properties=("risk_score", "count"),
    ).reset_index().sort_values("avg_risk")
    
    bar_colors = []
    for score in city_risk["avg_risk"]:
        if score <= 33:    bar_colors.append(COLORS["success"])
        elif score <= 66:  bar_colors.append(COLORS["warning"])
        else:              bar_colors.append(COLORS["danger"])
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig_city = go.Figure(go.Bar(
            x=city_risk["avg_risk"],
            y=city_risk["city"],
            orientation="h",
            marker_color=bar_colors,
            text=[f"{s:.1f}" for s in city_risk["avg_risk"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Avg Risk: %{x:.1f}<br>%{customdata:,} properties<extra></extra>",
            customdata=city_risk["properties"],
        ))
        fig_city.update_layout(
            title="Average Risk Score by City",
            xaxis_title="Risk Score (0-100)",
            yaxis_title="",
            height=350,
            xaxis=dict(range=[0, 100]),
            showlegend=False,
        )
        st.plotly_chart(apply_theme(fig_city), use_container_width=True)
    
    with col2:
        st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
        safest = city_risk.iloc[0]
        riskiest = city_risk.iloc[-1]
        
        info_card("Safest City", safest["city"], f"Avg risk: {safest['avg_risk']:.1f}/100")
        info_card("Riskiest City", riskiest["city"], f"Avg risk: {riskiest['avg_risk']:.1f}/100")
    
    # ── Risk Distribution Histogram ────────────────────────────────────────
    section_header("Risk Score Distribution", "How risk is spread across all properties")
    
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(
        x=df_risk["risk_score"],
        nbinsx=30,
        marker_color=COLORS["primary"],
        opacity=0.85,
        hovertemplate="Risk score: %{x:.0f}<br>Properties: %{y}<extra></extra>",
    ))
    fig_hist.add_vline(x=33, line_dash="dash", line_color=COLORS["text_muted"],
                       annotation_text="Low | Medium", annotation_position="top")
    fig_hist.add_vline(x=66, line_dash="dash", line_color=COLORS["text_muted"],
                       annotation_text="Medium | High", annotation_position="top")
    fig_hist.update_layout(
        title="Distribution of Risk Scores",
        xaxis_title="Risk Score (0-100)",
        yaxis_title="Number of Properties",
        height=350,
        bargap=0.05,
    )
    st.plotly_chart(apply_theme(fig_hist), use_container_width=True)
    
    # ── Risk Factor Heatmap (FIXED title spacing) ──────────────────────────
    section_header("Risk Factor Heatmap", "How each city scores on each risk dimension")
    
    risk_factors = market_stats.set_index("city")[[
        "crime_index", "market_volatility",
        "growth_score", "infrastructure_score",
    ]].copy()
    
    risk_factors["growth_score"] = 100 - risk_factors["growth_score"]
    risk_factors["infrastructure_score"] = 100 - risk_factors["infrastructure_score"]
    risk_factors.columns = ["Crime", "Volatility", "Low Growth", "Low Infrastructure"]
    
    risk_factors_norm = risk_factors.copy()
    for col in risk_factors_norm.columns:
        col_min, col_max = risk_factors_norm[col].min(), risk_factors_norm[col].max()
        if col_max > col_min:
            risk_factors_norm[col] = (
                (risk_factors_norm[col] - col_min) / (col_max - col_min) * 100
            )
    
    fig_heat = go.Figure(go.Heatmap(
        z=risk_factors_norm.values,
        x=risk_factors_norm.columns.tolist(),
        y=risk_factors_norm.index.tolist(),
        colorscale=[
            [0.0, COLORS["success_light"]],
            [0.5, COLORS["warning_light"]],
            [1.0, COLORS["danger_light"]],
        ],
        text=risk_factors.round(0).values,
        texttemplate="%{text}",
        textfont={"size": 13, "color": COLORS["text_primary"]},
        hovertemplate="<b>%{y}</b><br>%{x}: %{text}<extra></extra>",
        colorbar=dict(title="Relative<br>Risk", thickness=15),
    ))
    fig_heat.update_layout(
        title=dict(
            text="City × Risk Factor Heatmap",
            y=0.97,
            yanchor="top",
        ),
        height=420,
        xaxis=dict(side="bottom"),   # ← moved labels to BOTTOM (was top, causing overlap)
        yaxis=dict(autorange="reversed"),
        margin=dict(t=70, b=80, l=100, r=20),
    )
    st.plotly_chart(apply_theme(fig_heat), use_container_width=True)
    
    st.markdown(
        f"<p style='color: {COLORS['text_muted']}; font-size: 0.8rem;'>"
        f"Values are raw scores; colors normalized within each column. Darker = higher risk."
        f"</p>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════
# TAB 2: LOCALITY RISK EXPLORER (no more dataset table!)
# ══════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown(
        f"<p style='color: {COLORS['text_secondary']}; margin: 1rem 0 1.5rem 0;'>"
        f"Drill down by City → Locality to see detailed risk profiles. "
        f"No need to pick individual properties — risk is locality-driven."
        f"</p>",
        unsafe_allow_html=True,
    )
    
    # ── Selector row ───────────────────────────────────────────────────────
    sel_col1, sel_col2 = st.columns(2)
    
    with sel_col1:
        sel_city = st.selectbox("City", CITIES, key="risk_explore_city")
    
    with sel_col2:
        localities = get_localities_for_city(sel_city)
        if localities:
            sel_locality = st.selectbox("Locality", localities, key="risk_explore_locality")
        else:
            st.warning(f"No localities for {sel_city}")
            sel_locality = None
    
    if sel_locality:
        divider()
        
        # ── Get locality data ──────────────────────────────────────────────
        locality_props = df_risk[
            (df_risk["city"] == sel_city) &
            (df_risk["locality"] == sel_locality)
        ]
        
        if len(locality_props) == 0:
            st.warning("No properties found for this locality.")
        else:
            # Get representative property (median) for risk display
            sample_prop = locality_props.iloc[len(locality_props) // 2]
            
            # Header
            st.markdown(
                f"""
                <div style="background: {COLORS['primary_light']}; 
                            border-left: 4px solid {COLORS['primary']};
                            padding: 1rem 1.25rem; border-radius: 8px;
                            margin-bottom: 1.5rem;">
                    <div style="font-size: 0.75rem; color: {COLORS['primary_dark']}; 
                                font-weight: 600; text-transform: uppercase;
                                letter-spacing: 0.05em;">
                        Risk Profile
                    </div>
                    <div style="font-size: 1.5rem; font-weight: 700; 
                                color: {COLORS['text_primary']}; margin-top: 0.25rem;">
                        {sel_locality}, {sel_city}
                    </div>
                    <div style="color: {COLORS['text_secondary']}; font-size: 0.9rem;">
                        {len(locality_props):,} properties analyzed
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            
            # ── Risk Gauge + Summary ───────────────────────────────────────
            section_header("Locality Risk Score", "Risk assessment for this area")
            
            avg_locality_risk = locality_props["risk_score"].mean()
            
            # Determine category
            if avg_locality_risk <= 33: risk_cat = "Low"
            elif avg_locality_risk <= 66: risk_cat = "Medium"
            else: risk_cat = "High"
            
            gcol1, gcol2 = st.columns([1, 2])
            
            with gcol1:
                fig_gauge = risk_gauge(score=avg_locality_risk, category=risk_cat)
                st.plotly_chart(fig_gauge, use_container_width=True)
            
            with gcol2:
                st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
                
                risk_color = {
                    "Low":    COLORS["success"],
                    "Medium": COLORS["warning"],
                    "High":   COLORS["danger"],
                }.get(risk_cat, COLORS["warning"])
                
                interpretation = {
                    "Low":    "This locality has favorable risk characteristics. Low crime, stable market, strong demand. Suitable for long-term holds.",
                    "Medium": "Moderate risk profile. Mixed signals across factors. Acceptable for diversified portfolios.",
                    "High":   "Elevated risk across multiple factors. Higher potential downside. Suitable for risk-tolerant investors.",
                }.get(risk_cat, "")
                
                st.markdown(
                    f"""
                    <div style="background: {hex_to_rgba(risk_color, 0.08)};
                                border: 1px solid {risk_color};
                                border-radius: 12px; padding: 1.25rem 1.5rem;">
                        <div style="font-size: 0.7rem; font-weight: 700;
                                    color: {risk_color}; text-transform: uppercase;
                                    letter-spacing: 0.05em;">
                            {risk_cat} Risk Category
                        </div>
                        <div style="color: {COLORS['text_primary']}; font-size: 1rem;
                                    line-height: 1.6; margin-top: 0.75rem;">
                            {interpretation}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            
            # ── Radar: Locality vs City ────────────────────────────────────
            section_header(
                "Risk Factor Profile",
                f"{sel_locality} vs {sel_city} average",
            )
            
            # Locality values (from representative property — these are city-level anyway)
            crime = sample_prop["crime_index"]
            volat = sample_prop["market_volatility"]
            demand = locality_props["listing_density"].mean()
            growth = sample_prop["growth_score"]
            infra = sample_prop["infrastructure_score"]
            
            crime_norm = min(crime / 50 * 100, 100)
            volat_norm = min(volat / 80 * 100, 100)
            demand_norm = max(0, 100 - min(demand / 100 * 100, 100))
            growth_norm = 100 - growth
            infra_norm = 100 - infra
            
            radar_categories = ["Crime", "Volatility", "Low Demand", "Low Growth", "Low Infrastructure"]
            locality_values = [crime_norm, volat_norm, demand_norm, growth_norm, infra_norm]
            
            # City average for comparison
            city_props = df_risk[df_risk["city"] == sel_city]
            city_demand = city_props["listing_density"].mean()
            city_demand_norm = max(0, 100 - min(city_demand / 100 * 100, 100))
            
            city_values = [crime_norm, volat_norm, city_demand_norm, growth_norm, infra_norm]
            
            rcol1, rcol2 = st.columns([2, 1])
            
            with rcol1:
                fig_radar = go.Figure()
                fig_radar.add_trace(go.Scatterpolar(
                    r=locality_values + [locality_values[0]],
                    theta=radar_categories + [radar_categories[0]],
                    fill="toself",
                    name=f"{sel_locality}",
                    line_color=COLORS["primary"],
                    fillcolor=hex_to_rgba(COLORS["primary"], 0.2),
                ))
                fig_radar.add_trace(go.Scatterpolar(
                    r=city_values + [city_values[0]],
                    theta=radar_categories + [radar_categories[0]],
                    fill="toself",
                    name=f"{sel_city} Average",
                    line_color=COLORS["text_muted"],
                    line_dash="dash",
                    fillcolor=hex_to_rgba(COLORS["text_muted"], 0.1),
                ))
                fig_radar.update_layout(
                    title="Risk Factor Profile",
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 100]),
                        bgcolor=COLORS["bg"],
                    ),
                    height=400,
                    showlegend=True,
                    legend=dict(orientation="h", yanchor="bottom", y=-0.15,
                                xanchor="center", x=0.5),
                )
                st.plotly_chart(apply_theme(fig_radar), use_container_width=True)
            
            with rcol2:
                st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
                info_card("Crime Index", f"{crime:.0f}", "Weight: 30%")
                info_card("Volatility", f"{volat:.0f}", "Weight: 25%")
                info_card("Listings Density", f"{int(demand)}", "Weight: 20%")
            
            # ── Locality Stats Cards ───────────────────────────────────────
            section_header(
                "Locality Statistics",
                f"Property market snapshot for {sel_locality}",
            )
            
            stat1, stat2, stat3, stat4 = st.columns(4)
            
            with stat1:
                st.metric(
                    "Total Listings",
                    f"{len(locality_props):,}",
                )
            with stat2:
                st.metric(
                    "Median Price",
                    format_inr(locality_props["listed_price"].median()),
                )
            with stat3:
                st.metric(
                    "Median PPSF",
                    f"₹{locality_props['price_per_sqft'].median():,.0f}",
                )
            with stat4:
                st.metric(
                    "Avg Risk",
                    f"{avg_locality_risk:.1f}/100",
                )
            
            # ── Compare to other localities in the same city ───────────────
            section_header(
                "How This Locality Ranks",
                f"Risk position among {sel_city}'s localities",
            )
            
            city_locality_risk = df_risk[df_risk["city"] == sel_city].groupby("locality").agg(
                avg_risk=("risk_score", "mean"),
                count=("risk_score", "count"),
            ).reset_index()
            city_locality_risk = city_locality_risk[city_locality_risk["count"] >= 5]
            city_locality_risk = city_locality_risk.sort_values("avg_risk")
            
            # Find this locality's rank
            this_loc_data = city_locality_risk[city_locality_risk["locality"] == sel_locality]
            if len(this_loc_data) > 0:
                this_rank = city_locality_risk.reset_index(drop=True).index[
                    city_locality_risk.reset_index(drop=True)["locality"] == sel_locality
                ].tolist()
                rank_position = this_rank[0] + 1 if this_rank else None
                total_localities = len(city_locality_risk)
                
                # Top 5 safest + this locality + bottom 5 riskiest if not in those
                top_5 = city_locality_risk.head(5)
                bot_5 = city_locality_risk.tail(5)
                display_locs = pd.concat([top_5, bot_5]).drop_duplicates()
                if sel_locality not in display_locs["locality"].values:
                    display_locs = pd.concat([
                        display_locs,
                        city_locality_risk[city_locality_risk["locality"] == sel_locality]
                    ])
                display_locs = display_locs.sort_values("avg_risk").reset_index(drop=True)
                
                # Bar colors with highlight for selected
                colors = []
                for loc in display_locs["locality"]:
                    if loc == sel_locality:
                        colors.append(COLORS["primary"])
                    else:
                        score = display_locs[display_locs["locality"] == loc]["avg_risk"].iloc[0]
                        if score <= 33:    colors.append(hex_to_rgba(COLORS["success"], 0.6))
                        elif score <= 66:  colors.append(hex_to_rgba(COLORS["warning"], 0.6))
                        else:              colors.append(hex_to_rgba(COLORS["danger"], 0.6))
                
                fig_rank = go.Figure(go.Bar(
                    x=display_locs["avg_risk"],
                    y=display_locs["locality"],
                    orientation="h",
                    marker_color=colors,
                    text=[f"{s:.1f}" for s in display_locs["avg_risk"]],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Risk: %{x:.1f}<extra></extra>",
                ))
                fig_rank.update_layout(
                    title=f"Risk Ranking — {sel_locality} highlighted",
                    xaxis_title="Risk Score",
                    yaxis_title="",
                    height=max(350, len(display_locs) * 35),
                    xaxis=dict(range=[0, 100]),
                    showlegend=False,
                )
                st.plotly_chart(apply_theme(fig_rank), use_container_width=True)
                
                if rank_position:
                    percentile = (1 - rank_position / total_localities) * 100
                    st.markdown(
                        f"<p style='color: {COLORS['text_muted']}; font-size: 0.9rem;'>"
                        f"<b style='color: {COLORS['text_primary']}'>{sel_locality}</b> "
                        f"ranks <b style='color: {COLORS['primary']}'>#{rank_position}</b> "
                        f"out of <b>{total_localities}</b> localities in {sel_city} by risk "
                        f"(safer than {percentile:.0f}% of city)."
                        f"</p>",
                        unsafe_allow_html=True,
                    )
            else:
                st.info(f"Not enough comparable localities in {sel_city} for ranking.")