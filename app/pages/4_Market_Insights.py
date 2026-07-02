"""
Market Insights Page
────────────────────
Three tabs:
  1. City Comparison       — head-to-head metrics across all 7 cities
  2. Top Localities        — best investment localities (ranked)
  3. Market Trends         — price segments, BHK demand, amenity patterns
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
from app.utils.constants import CITIES
from app.utils.loaders import (
    load_properties, load_market_stats, load_locality_stats,
)
from app.utils.formatting import format_inr, format_pct, format_area
from app.components import (
    divider, section_header, info_card, apply_theme,
)

from src.engines import calculate_risk_score, calculate_roi


# ── Page Config ───────────────────────────────────────────────────────────
st.set_page_config(page_title="Market Insights", layout="wide")
inject_css(st)


# ── Helper: hex to rgba ───────────────────────────────────────────────────
def hex_to_rgba(hex_color: str, alpha: float = 0.2) -> str:
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ── Resources ─────────────────────────────────────────────────────────────
df_all       = load_properties()
market_stats = load_market_stats()
loc_stats    = load_locality_stats()


# ── Cached computations ───────────────────────────────────────────────────
@st.cache_data(show_spinner="Computing market analytics...")
def compute_enriched(_hash: int) -> pd.DataFrame:
    """Add risk + ROI to full dataset."""
    df = calculate_risk_score(df_all)
    df = calculate_roi(df)
    return df


df_enriched = compute_enriched(len(df_all))


# ── Header ────────────────────────────────────────────────────────────────
st.title("Market Insights")
st.markdown(
    f"<p style='color: {COLORS['text_secondary']}; font-size: 1rem; "
    f"margin-bottom: 1.5rem;'>"
    f"Where to invest? Discover the best cities, top localities, and "
    f"emerging market trends across Indian real estate."
    f"</p>",
    unsafe_allow_html=True,
)


# ════════════════════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs([
    "City Comparison",
    "Top Localities",
    "Market Trends",
])


# ══════════════════════════════════════════════════════════════════════════
# TAB 1: CITY COMPARISON
# ══════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown(
        f"<p style='color: {COLORS['text_secondary']}; margin: 1rem 0 1.5rem 0;'>"
        f"Side-by-side comparison of all 7 cities across price, returns, and risk."
        f"</p>",
        unsafe_allow_html=True,
    )
    
    # ── KPI strip ──────────────────────────────────────────────────────────
    section_header("Market Snapshot", "Key numbers across all 7 cities")
    
    total_props = len(df_all)
    total_localities = df_all.groupby("city")["locality"].nunique().sum()
    median_price = df_all["listed_price"].median()
    avg_appreciation = market_stats["annual_appreciation_pct"].mean()
    
    k1, k2, k3, k4 = st.columns(4)
    with k1: st.metric("Total Properties", f"{total_props:,}")
    with k2: st.metric("Total Localities", f"{total_localities:,}")
    with k3: st.metric("Median Price", format_inr(median_price))
    with k4: st.metric("Avg Appreciation", f"{avg_appreciation:.1f}%/yr")
    
    # ── City metrics table (visual, not Excel) ─────────────────────────────
    section_header("City-by-City Breakdown", "All key metrics in one view")
    
    city_summary = df_enriched.groupby("city").agg(
        listings=("listed_price", "count"),
        median_price=("listed_price", "median"),
        median_ppsf=("price_per_sqft", "median"),
        avg_risk=("risk_score", "mean"),
        avg_roi=("roi_3y_pct", "mean"),
    ).reset_index()
    
    # Merge market_stats
    city_summary = city_summary.merge(
        market_stats[["city", "annual_appreciation_pct", "rental_yield_pct", "growth_score"]],
        on="city",
    )
    
    # Render as cards (not a table)
    for idx, row in city_summary.iterrows():
        risk_color = (
            COLORS["success"] if row["avg_risk"] <= 33
            else COLORS["warning"] if row["avg_risk"] <= 66
            else COLORS["danger"]
        )
        roi_color = (
            COLORS["success"] if row["avg_roi"] >= 40
            else COLORS["warning"] if row["avg_roi"] >= 25
            else COLORS["danger"]
        )
        
        st.markdown(
            f"""
            <div style="background: {COLORS['bg']}; 
                        border: 1px solid {COLORS['border']};
                        border-radius: 12px; padding: 1.25rem 1.5rem;
                        margin-bottom: 0.75rem;
                        display: grid; 
                        grid-template-columns: 1.2fr 1fr 1fr 1fr 1fr 1fr 1fr;
                        gap: 1.5rem; align-items: center;">
                <div>
                    <div style="font-size: 1.15rem; font-weight: 700; 
                                color: {COLORS['text_primary']};">
                        {row['city']}
                    </div>
                    <div style="font-size: 0.8rem; color: {COLORS['text_muted']};">
                        {int(row['listings']):,} properties
                    </div>
                </div>
                <div>
                    <div style="font-size: 0.7rem; color: {COLORS['text_muted']};
                                text-transform: uppercase; letter-spacing: 0.05em;
                                font-weight: 600;">Median Price</div>
                    <div style="font-size: 1rem; font-weight: 700; 
                                color: {COLORS['text_primary']}; margin-top: 0.25rem;">
                        {format_inr(row['median_price'])}
                    </div>
                </div>
                <div>
                    <div style="font-size: 0.7rem; color: {COLORS['text_muted']};
                                text-transform: uppercase; letter-spacing: 0.05em;
                                font-weight: 600;">PPSF</div>
                    <div style="font-size: 1rem; font-weight: 700; 
                                color: {COLORS['text_primary']}; margin-top: 0.25rem;">
                        ₹{row['median_ppsf']:,.0f}
                    </div>
                </div>
                <div>
                    <div style="font-size: 0.7rem; color: {COLORS['text_muted']};
                                text-transform: uppercase; letter-spacing: 0.05em;
                                font-weight: 600;">Appreciation</div>
                    <div style="font-size: 1rem; font-weight: 700; 
                                color: {COLORS['primary']}; margin-top: 0.25rem;">
                        {row['annual_appreciation_pct']:.1f}%/yr
                    </div>
                </div>
                <div>
                    <div style="font-size: 0.7rem; color: {COLORS['text_muted']};
                                text-transform: uppercase; letter-spacing: 0.05em;
                                font-weight: 600;">Rental Yield</div>
                    <div style="font-size: 1rem; font-weight: 700; 
                                color: {COLORS['text_primary']}; margin-top: 0.25rem;">
                        {row['rental_yield_pct']:.1f}%
                    </div>
                </div>
                <div>
                    <div style="font-size: 0.7rem; color: {COLORS['text_muted']};
                                text-transform: uppercase; letter-spacing: 0.05em;
                                font-weight: 600;">3Y ROI</div>
                    <div style="font-size: 1rem; font-weight: 700; 
                                color: {roi_color}; margin-top: 0.25rem;">
                        {row['avg_roi']:.1f}%
                    </div>
                </div>
                <div>
                    <div style="font-size: 0.7rem; color: {COLORS['text_muted']};
                                text-transform: uppercase; letter-spacing: 0.05em;
                                font-weight: 600;">Risk Score</div>
                    <div style="font-size: 1rem; font-weight: 700; 
                                color: {risk_color}; margin-top: 0.25rem;">
                        {row['avg_risk']:.1f}/100
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    
    # ── Scatter: Risk vs ROI per City ──────────────────────────────────────
    section_header(
        "Risk vs Return — Where Each City Sits",
        "The ideal city: high ROI + low risk (top-left)",
    )
    
    fig_scatter = go.Figure()
    
    for _, row in city_summary.iterrows():
        size = np.log(row["listings"]) * 8
        fig_scatter.add_trace(go.Scatter(
            x=[row["avg_risk"]],
            y=[row["avg_roi"]],
            mode="markers+text",
            marker=dict(
                size=size,
                color=COLORS["primary"],
                opacity=0.7,
                line=dict(width=2, color="white"),
            ),
            text=[row["city"]],
            textposition="top center",
            textfont=dict(size=12, color=COLORS["text_primary"], family="Inter"),
            name=row["city"],
            hovertemplate=(
                f"<b>{row['city']}</b><br>"
                f"Risk: {row['avg_risk']:.1f}<br>"
                f"ROI: {row['avg_roi']:.1f}%<br>"
                f"Listings: {int(row['listings']):,}<extra></extra>"
            ),
            showlegend=False,
        ))
    
    # Add quadrant lines at medians
    median_risk = city_summary["avg_risk"].median()
    median_roi = city_summary["avg_roi"].median()
    
    fig_scatter.add_vline(x=median_risk, line_dash="dash", 
                          line_color=COLORS["text_muted"], opacity=0.5)
    fig_scatter.add_hline(y=median_roi, line_dash="dash", 
                          line_color=COLORS["text_muted"], opacity=0.5)
    
    # Quadrant labels
    x_max = city_summary["avg_risk"].max() + 2
    x_min = city_summary["avg_risk"].min() - 2
    y_max = city_summary["avg_roi"].max() + 2
    y_min = city_summary["avg_roi"].min() - 2
    
    fig_scatter.add_annotation(
        x=x_min + 0.5, y=y_max,
        text="<b>IDEAL</b><br>Low risk + High ROI",
        showarrow=False,
        font=dict(size=10, color=COLORS["success"]),
        align="left",
    )
    fig_scatter.add_annotation(
        x=x_max - 0.5, y=y_min,
        text="<b>AVOID</b><br>High risk + Low ROI",
        showarrow=False,
        font=dict(size=10, color=COLORS["danger"]),
        align="right",
    )
    
    fig_scatter.update_layout(
        title="Risk vs ROI Map — Bubble size = number of listings",
        xaxis_title="Average Risk Score (lower is better →)",
        yaxis_title="Average 3-Year ROI %",
        height=500,
        xaxis=dict(autorange="reversed"),  # left = low risk = good
    )
    st.plotly_chart(apply_theme(fig_scatter), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# TAB 2: TOP LOCALITIES
# ══════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown(
        f"<p style='color: {COLORS['text_secondary']}; margin: 1rem 0 1.5rem 0;'>"
        f"Discover the best localities ranked by different criteria. "
        f"Filter by city and metric to find your ideal investment area."
        f"</p>",
        unsafe_allow_html=True,
    )
    
    # ── Controls ───────────────────────────────────────────────────────────
    ctrl1, ctrl2, ctrl3 = st.columns([1, 1.5, 1])
    
    with ctrl1:
        loc_city = st.selectbox(
            "City",
            ["All Cities"] + CITIES,
            key="loc_city",
        )
    
    with ctrl2:
        rank_by = st.selectbox(
            "Rank By",
            [
                "Most Affordable (Low Median Price)",
                "Most Premium (High Median Price)",
                "Best Value (Low PPSF)",
                "Most Listings (Liquidity)",
                "Highest Amenity Coverage",
            ],
            key="loc_rank_by",
        )
    
    with ctrl3:
        top_n = st.number_input(
            "Show top",
            min_value=5,
            max_value=30,
            value=10,
            step=1,
            key="loc_top_n",
        )
    
    # ── Build locality stats ───────────────────────────────────────────────
    if loc_city == "All Cities":
        filter_df = df_enriched
    else:
        filter_df = df_enriched[df_enriched["city"] == loc_city]
    
    locality_agg = filter_df.groupby(["city", "locality"]).agg(
        listings=("listed_price", "count"),
        median_price=("listed_price", "median"),
        median_ppsf=("price_per_sqft", "median"),
        avg_risk=("risk_score", "mean"),
        avg_roi=("roi_3y_pct", "mean"),
        avg_amenity=("amenity_score", "mean"),
    ).reset_index()
    
    # Filter localities with at least 5 listings (meaningful stats)
    locality_agg = locality_agg[locality_agg["listings"] >= 5]
    
    if len(locality_agg) == 0:
        st.warning("No localities meet the minimum listing threshold.")
    else:
        # Sort based on selection
        if rank_by == "Most Affordable (Low Median Price)":
            ranked = locality_agg.nsmallest(top_n, "median_price")
            metric_label = "Median Price"
            metric_format = lambda x: format_inr(x)
            metric_col = "median_price"
        elif rank_by == "Most Premium (High Median Price)":
            ranked = locality_agg.nlargest(top_n, "median_price")
            metric_label = "Median Price"
            metric_format = lambda x: format_inr(x)
            metric_col = "median_price"
        elif rank_by == "Best Value (Low PPSF)":
            ranked = locality_agg.nsmallest(top_n, "median_ppsf")
            metric_label = "PPSF"
            metric_format = lambda x: f"₹{x:,.0f}"
            metric_col = "median_ppsf"
        elif rank_by == "Most Listings (Liquidity)":
            ranked = locality_agg.nlargest(top_n, "listings")
            metric_label = "Listings"
            metric_format = lambda x: f"{int(x):,}"
            metric_col = "listings"
        else:  # Highest Amenity Coverage
            ranked = locality_agg.nlargest(top_n, "avg_amenity")
            metric_label = "Amenity Score"
            metric_format = lambda x: f"{x:.0f}/100"
            metric_col = "avg_amenity"
        
        ranked = ranked.reset_index(drop=True)
        
        divider()
        
        # ── Display as ranked cards ────────────────────────────────────────
        section_header(
            f"Top {len(ranked)} Localities",
            f"Ranked by {rank_by.lower()}"
            f"{' across all cities' if loc_city == 'All Cities' else f' in {loc_city}'}",
        )
        
        for rank, row in ranked.iterrows():
            risk_color = (
                COLORS["success"] if row["avg_risk"] <= 33
                else COLORS["warning"] if row["avg_risk"] <= 66
                else COLORS["danger"]
            )
            roi_color = (
                COLORS["success"] if row["avg_roi"] >= 40
                else COLORS["warning"] if row["avg_roi"] >= 25
                else COLORS["danger"]
            )
            
            amenity_display = f"{row['avg_amenity']:.0f}/100" if pd.notna(row['avg_amenity']) else "—"
            
            st.markdown(
                f"""
                <div style="background: {COLORS['bg']};
                            border: 1px solid {COLORS['border']};
                            border-radius: 12px; padding: 1.25rem 1.5rem;
                            margin-bottom: 0.75rem;
                            display: flex; align-items: center; gap: 1.5rem;
                            transition: all 0.2s ease;">
                    <div style="font-size: 2rem; font-weight: 800; 
                                color: {COLORS['primary']}; min-width: 50px;
                                letter-spacing: -0.04em;">
                        #{rank + 1}
                    </div>
                    <div style="flex: 1.5; min-width: 200px;">
                        <div style="font-size: 1.1rem; font-weight: 700; 
                                    color: {COLORS['text_primary']};">
                            {row['locality']}
                        </div>
                        <div style="font-size: 0.85rem; color: {COLORS['text_muted']};">
                            {row['city']} · {int(row['listings'])} listings
                        </div>
                    </div>
                    <div style="text-align: center; min-width: 110px;">
                        <div style="font-size: 0.7rem; color: {COLORS['text_muted']};
                                    text-transform: uppercase; letter-spacing: 0.05em;
                                    font-weight: 600;">{metric_label}</div>
                        <div style="font-size: 1.05rem; font-weight: 700; 
                                    color: {COLORS['primary']}; margin-top: 0.25rem;">
                            {metric_format(row[metric_col])}
                        </div>
                    </div>
                    <div style="text-align: center; min-width: 90px;">
                        <div style="font-size: 0.7rem; color: {COLORS['text_muted']};
                                    text-transform: uppercase; letter-spacing: 0.05em;
                                    font-weight: 600;">3Y ROI</div>
                        <div style="font-size: 1.05rem; font-weight: 700; 
                                    color: {roi_color}; margin-top: 0.25rem;">
                            {row['avg_roi']:.1f}%
                        </div>
                    </div>
                    <div style="text-align: center; min-width: 90px;">
                        <div style="font-size: 0.7rem; color: {COLORS['text_muted']};
                                    text-transform: uppercase; letter-spacing: 0.05em;
                                    font-weight: 600;">Risk</div>
                        <div style="font-size: 1.05rem; font-weight: 700; 
                                    color: {risk_color}; margin-top: 0.25rem;">
                            {row['avg_risk']:.0f}/100
                        </div>
                    </div>
                    <div style="text-align: center; min-width: 90px;">
                        <div style="font-size: 0.7rem; color: {COLORS['text_muted']};
                                    text-transform: uppercase; letter-spacing: 0.05em;
                                    font-weight: 600;">Amenities</div>
                        <div style="font-size: 1.05rem; font-weight: 700; 
                                    color: {COLORS['text_primary']}; margin-top: 0.25rem;">
                            {amenity_display}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════════
# TAB 3: MARKET TRENDS
# ══════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown(
        f"<p style='color: {COLORS['text_secondary']}; margin: 1rem 0 1.5rem 0;'>"
        f"Explore market patterns across price segments, property sizes, "
        f"and amenity adoption."
        f"</p>",
        unsafe_allow_html=True,
    )
    
    # ── Price Segment Distribution ─────────────────────────────────────────
    section_header(
        "Price Segment Distribution",
        "How the market is split across affordability tiers",
    )
    
    bins = [0, 2e6, 5e6, 1e7, 2e7, 5e7, float("inf")]
    labels = ["<₹20L", "₹20-50L", "₹50L-1Cr", "₹1-2Cr", "₹2-5Cr", ">₹5Cr"]
    df_all_copy = df_all.copy()
    df_all_copy["segment"] = pd.cut(df_all_copy["listed_price"], bins=bins, labels=labels)
    
    segment_counts = df_all_copy["segment"].value_counts().reindex(labels)
    
    fig_seg = go.Figure(go.Bar(
        x=segment_counts.index.astype(str),
        y=segment_counts.values,
        marker_color=COLORS["primary"],
        text=[f"{v:,}" for v in segment_counts.values],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>%{y:,} properties<extra></extra>",
    ))
    fig_seg.update_layout(
        title="Properties by Price Segment",
        xaxis_title="Price Range",
        yaxis_title="Number of Properties",
        height=350,
    )
    st.plotly_chart(apply_theme(fig_seg), use_container_width=True)
    
    # ── BHK Distribution by City (stacked) ─────────────────────────────────
    section_header(
        "BHK Distribution by City",
        "What sizes are listed in each city",
    )
    
    bhk_by_city = df_all.groupby(["city", "bhk"]).size().reset_index(name="count")
    bhk_by_city = bhk_by_city[bhk_by_city["bhk"].between(1, 5)]
    bhk_by_city["bhk_label"] = bhk_by_city["bhk"].astype(int).astype(str) + " BHK"
    
    pivot = bhk_by_city.pivot(index="city", columns="bhk_label", values="count").fillna(0)
    
    bhk_colors = [COLORS["primary"], COLORS["success"], COLORS["warning"], 
                  COLORS["info"], "#8B5CF6"]
    
    fig_bhk = go.Figure()
    for i, col in enumerate(pivot.columns):
        fig_bhk.add_trace(go.Bar(
            name=col,
            x=pivot.index,
            y=pivot[col],
            marker_color=bhk_colors[i % len(bhk_colors)],
            hovertemplate=f"<b>{col}</b><br>%{{x}}: %{{y:,}}<extra></extra>",
        ))
    
    fig_bhk.update_layout(
        title="Property Sizes Available Across Cities",
        barmode="stack",
        xaxis_title="",
        yaxis_title="Number of Properties",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(apply_theme(fig_bhk), use_container_width=True)
    
    # ── Amenity Adoption ───────────────────────────────────────────────────
    section_header(
        "Amenity Adoption",
        "How common each amenity is across properties (where data exists)",
    )
    
    amenity_cols = [c for c in df_all.columns if c.startswith("amen_")]
    
    if amenity_cols:
        amenity_data = []
        for col in amenity_cols:
            # Convert to bool/num safely
            series = df_all[col].map({
                True: 1, False: 0,
                "True": 1, "False": 0,
                "true": 1, "false": 0,
                1: 1, 0: 0,
            })
            non_null = series.notna().sum()
            if non_null > 0:
                pct = series.mean() * 100
                amenity_data.append({
                    "amenity": col.replace("amen_", "").replace("_", " ").title(),
                    "pct": pct,
                    "count": int(series.sum()),
                })
        
        if amenity_data:
            amen_df = pd.DataFrame(amenity_data).sort_values("pct", ascending=True)
            
            fig_amen = go.Figure(go.Bar(
                x=amen_df["pct"],
                y=amen_df["amenity"],
                orientation="h",
                marker_color=COLORS["primary"],
                text=[f"{p:.1f}%" for p in amen_df["pct"]],
                textposition="outside",
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "%{x:.1f}% of properties<br>"
                    "%{customdata:,} listings<extra></extra>"
                ),
                customdata=amen_df["count"],
            ))
            fig_amen.update_layout(
                title="Amenity Prevalence (% of properties with each feature)",
                xaxis_title="% of Properties",
                yaxis_title="",
                height=450,
                xaxis=dict(range=[0, 100]),
            )
            st.plotly_chart(apply_theme(fig_amen), use_container_width=True)
            
            st.markdown(
                f"<p style='color: {COLORS['text_muted']}; font-size: 0.8rem;'>"
                f"Note: Amenity data is only available for properties with this metadata "
                f"(primarily Ahmedabad listings)."
                f"</p>",
                unsafe_allow_html=True,
            )
    
    # ── City × Price Heatmap ───────────────────────────────────────────────
    section_header(
        "Price Concentration by City",
        "Where most listings sit on the price spectrum",
    )
    
    df_seg = df_all.copy()
    df_seg["segment"] = pd.cut(df_seg["listed_price"], bins=bins, labels=labels)
    
    pivot_seg = df_seg.groupby(["city", "segment"], observed=True).size().unstack(fill_value=0)
    pivot_seg = pivot_seg[labels]  # ensure column order
    
    # Normalize per row (city) to show distribution
    pivot_pct = pivot_seg.div(pivot_seg.sum(axis=1), axis=0) * 100
    
    fig_heat2 = go.Figure(go.Heatmap(
        z=pivot_pct.values,
        x=[str(c) for c in pivot_pct.columns],
        y=pivot_pct.index.tolist(),
        colorscale=[
            [0.0, COLORS["bg_secondary"]],
            [0.5, hex_to_rgba(COLORS["primary"], 0.5)],
            [1.0, COLORS["primary"]],
        ],
        text=pivot_pct.round(1).values,
        texttemplate="%{text}%",
        textfont={"size": 12, "color": COLORS["text_primary"]},
        hovertemplate="<b>%{y}</b><br>%{x}: %{text}% of listings<extra></extra>",
        colorbar=dict(title="% of<br>Listings", thickness=15),
    ))
    fig_heat2.update_layout(
        title="City × Price Segment (% of city's listings)",
        height=400,
        xaxis=dict(side="bottom", title="Price Segment"),
        yaxis=dict(autorange="reversed", title=""),
        margin=dict(t=60, b=60, l=100, r=20),
    )
    st.plotly_chart(apply_theme(fig_heat2), use_container_width=True)
    
    st.markdown(
        f"<p style='color: {COLORS['text_muted']}; font-size: 0.8rem;'>"
        f"Each row sums to 100%. Shows what % of a city's listings fall in each price band."
        f"</p>",
        unsafe_allow_html=True,
    )