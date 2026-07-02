"""
Investment Recommendation Page
──────────────────────────────
Two tabs:
  1. Single Property — full investment thesis for one property
  2. Top Opportunities — discover best BUY candidates from filtered listings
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
from app.utils.loaders import (
    load_properties, load_market_stats, load_locality_stats,
    load_model, load_preprocessor,
)
from app.utils.formatting import format_inr, format_pct, format_area
from app.components import (
    divider, section_header, info_card,
    apply_theme, forecast_chart,
    property_filter_inline, apply_filters, render_property_table,
)
from app.services import (
    predict_existing_property, predict_bulk, rank_properties,
)


# ── Page Config ───────────────────────────────────────────────────────────
st.set_page_config(page_title="Investment Recommendation", layout="wide")
inject_css(st)


# ── Resources ─────────────────────────────────────────────────────────────
df_all       = load_properties()
market_stats = load_market_stats()
loc_stats    = load_locality_stats()
model        = load_model()
preprocessor = load_preprocessor()


# ── Header ────────────────────────────────────────────────────────────────
st.title("Investment Recommendation")
st.markdown(
    f"<p style='color: {COLORS['text_secondary']}; font-size: 1rem; "
    f"margin-bottom: 1.5rem;'>"
    f"Data-driven Buy / Hold / Sell decisions backed by valuation, risk, "
    f"and ROI analysis."
    f"</p>",
    unsafe_allow_html=True,
)


# ════════════════════════════════════════════════════════════════════════════
# HERO DECISION CARD
# ════════════════════════════════════════════════════════════════════════════
def render_decision_hero(result: dict):
    rec        = result.get("recommendation", "HOLD")
    reason     = result.get("recommendation_reason", "")
    confidence = result.get("confidence", "Medium")
    
    rec_colors = {
        "BUY":  (COLORS["success"], COLORS["success_light"], "Strong investment opportunity"),
        "HOLD": (COLORS["warning"], COLORS["warning_light"], "Wait for a better signal"),
        "SELL": (COLORS["danger"],  COLORS["danger_light"],  "Consider exiting this position"),
    }
    main_color, bg_color, tagline = rec_colors.get(rec, rec_colors["HOLD"])
    
    st.markdown(
        f"""
        <div style="background: {bg_color};
                    border: 2px solid {main_color};
                    border-radius: 16px;
                    padding: 2rem 2.5rem;
                    margin: 1.5rem 0;
                    text-align: center;">
            <div style="font-size: 0.75rem; font-weight: 600; 
                        color: {main_color}; text-transform: uppercase;
                        letter-spacing: 0.1em; margin-bottom: 0.5rem;">
                Recommendation
            </div>
            <div style="font-size: 4rem; font-weight: 800; 
                        color: {main_color}; line-height: 1;
                        letter-spacing: -0.04em; margin: 0.5rem 0;">
                {rec}
            </div>
            <div style="font-size: 1rem; color: {COLORS['text_secondary']}; 
                        font-weight: 500; margin-top: 0.5rem;">
                {tagline}
            </div>
            <div style="margin-top: 1.5rem; padding-top: 1.25rem; 
                        border-top: 1px solid {main_color}33;">
                <div style="color: {COLORS['text_primary']}; font-size: 0.95rem; 
                            line-height: 1.6; max-width: 700px; margin: 0 auto;">
                    {reason}
                </div>
                <div style="margin-top: 0.75rem; font-size: 0.75rem; 
                            color: {COLORS['text_muted']};">
                    Model Confidence: <b style="color: {main_color}">{confidence}</b>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ════════════════════════════════════════════════════════════════════════════
# DECISION FACTORS
# ════════════════════════════════════════════════════════════════════════════
def render_decision_factors(result: dict):
    section_header("Decision Factors", "What drove this recommendation")
    
    valuation  = str(result.get("valuation", "—"))
    gap_pct    = result.get("price_gap_pct", 0)
    risk_cat   = str(result.get("risk_category", "—"))
    risk_score = result.get("risk_score", 0)
    roi_3y     = result.get("roi_3y_pct", 0)
    roi_cat    = str(result.get("roi_category", "—"))
    confidence = str(result.get("confidence", "—"))
    
    val_color = {
        "Strongly Undervalued": COLORS["success"],
        "Undervalued":          COLORS["success"],
        "Fair":                 COLORS["info"],
        "Overvalued":           COLORS["danger"],
        "Strongly Overvalued":  COLORS["danger"],
    }.get(valuation, COLORS["info"])
    
    risk_color = {
        "Low":    COLORS["success"],
        "Medium": COLORS["warning"],
        "High":   COLORS["danger"],
    }.get(risk_cat, COLORS["warning"])
    
    roi_color = {
        "High":   COLORS["success"],
        "Medium": COLORS["warning"],
        "Low":    COLORS["danger"],
    }.get(roi_cat, COLORS["warning"])
    
    conf_color = {
        "High":   COLORS["success"],
        "Medium": COLORS["warning"],
        "Low":    COLORS["danger"],
    }.get(confidence, COLORS["warning"])
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(
            f"""
            <div class="factor-card">
                <div class="factor-label">Valuation</div>
                <div class="factor-value" style="color: {val_color}; font-size: 1.15rem;">
                    {valuation}
                </div>
                <div class="factor-sub">{format_pct(gap_pct, signed=True)} vs predicted</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    
    with col2:
        st.markdown(
            f"""
            <div class="factor-card">
                <div class="factor-label">Risk Level</div>
                <div class="factor-value" style="color: {risk_color};">
                    {risk_cat}
                </div>
                <div class="factor-sub">Score: {risk_score:.0f}/100</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    
    with col3:
        st.markdown(
            f"""
            <div class="factor-card">
                <div class="factor-label">3-Year ROI</div>
                <div class="factor-value" style="color: {roi_color};">
                    {format_pct(roi_3y)}
                </div>
                <div class="factor-sub">{roi_cat} return category</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    
    with col4:
        st.markdown(
            f"""
            <div class="factor-card">
                <div class="factor-label">Confidence</div>
                <div class="factor-value" style="color: {conf_color};">
                    {confidence}
                </div>
                <div class="factor-sub">Data quality signal</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ════════════════════════════════════════════════════════════════════════════
# FINANCIAL BREAKDOWN
# ════════════════════════════════════════════════════════════════════════════
def render_financial_breakdown(result: dict):
    section_header("Financial Breakdown", "Where the returns come from over 3 years")
    
    listed       = result.get("listed_price", 0)
    future_3y    = result.get("future_price_3y", listed * 1.23)
    rental_3y    = result.get("rental_income_3y", listed * 0.10)
    roi_3y       = result.get("roi_3y_pct", 0)
    
    appreciation = future_3y - listed
    total_return = appreciation + rental_3y
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=["Returns"],
            x=[appreciation],
            name="Capital Appreciation",
            orientation="h",
            marker_color=COLORS["primary"],
            text=format_inr(appreciation),
            textposition="inside",
            textfont=dict(color="white", size=14, family="Inter"),
            hovertemplate="<b>Capital Appreciation</b><br>%{x:,.0f}<extra></extra>",
        ))
        fig.add_trace(go.Bar(
            y=["Returns"],
            x=[rental_3y],
            name="Rental Income",
            orientation="h",
            marker_color=COLORS["success"],
            text=format_inr(rental_3y),
            textposition="inside",
            textfont=dict(color="white", size=14, family="Inter"),
            hovertemplate="<b>Rental Income</b><br>%{x:,.0f}<extra></extra>",
        ))
        fig.update_layout(
            title="3-Year Return Composition",
            barmode="stack",
            height=220,
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.4, xanchor="center", x=0.5),
            xaxis_title="Return (₹)",
            yaxis=dict(showticklabels=False),
            margin=dict(t=50, b=80, l=20, r=20),
        )
        st.plotly_chart(apply_theme(fig), use_container_width=True)
    
    with col2:
        col_a, col_b = st.columns(2)
        with col_a:
            info_card("Investment", format_inr(listed))
            info_card("Capital Gain (3Y)", format_inr(appreciation),
                      f"+{(appreciation/listed * 100):.1f}%" if listed else "—")
        with col_b:
            info_card("3Y Value", format_inr(future_3y))
            info_card("Rental Income (3Y)", format_inr(rental_3y),
                      f"+{(rental_3y/listed * 100):.1f}%" if listed else "—")
    
    # Total return banner
    st.markdown(
        f"""
        <div style="background: {COLORS['primary_light']}; 
                    border: 1px solid {COLORS['primary']};
                    border-radius: 12px; padding: 1.25rem 1.5rem; 
                    margin-top: 1rem; text-align: center;">
            <div style="font-size: 0.75rem; font-weight: 600; 
                        color: {COLORS['primary_dark']}; text-transform: uppercase;
                        letter-spacing: 0.05em;">
                Total 3-Year Return
            </div>
            <div style="font-size: 2.5rem; font-weight: 800; 
                        color: {COLORS['primary_dark']}; margin: 0.5rem 0; line-height: 1;">
                {format_pct(roi_3y)}
            </div>
            <div style="color: {COLORS['text_secondary']}; font-size: 0.9rem;">
                ≈ {format_inr(total_return)} on {format_inr(listed)} invested
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ════════════════════════════════════════════════════════════════════════════
# FORECAST
# ════════════════════════════════════════════════════════════════════════════
def render_forecast_section(result: dict):
    section_header("Price Forecast", "Projected appreciation over 5 years")
    
    base_price = result.get("listed_price", 0)
    years = [0, 1, 3, 5]
    prices = [
        base_price,
        result.get("future_price_1y", base_price * 1.07),
        result.get("future_price_3y", base_price * 1.23),
        result.get("future_price_5y", base_price * 1.41),
    ]
    
    fig = forecast_chart(years, prices, current_price=base_price)
    st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# RANKING CARD
# ════════════════════════════════════════════════════════════════════════════
def render_ranking_card(rank: int, prop: dict):
    """Single card for a ranked property."""
    listed       = prop.get("listed_price", 0)
    gap_pct      = prop.get("price_gap_pct", 0)
    roi_3y       = prop.get("roi_3y_pct", 0)
    risk_cat     = str(prop.get("risk_category", "—"))
    score        = prop.get("investment_score", 0)
    rec          = str(prop.get("recommendation", "HOLD")).upper()
    confidence   = str(prop.get("confidence", "—"))
    
    rec_class = {"BUY": "rank-rec-buy", "HOLD": "rank-rec-hold", "SELL": "rank-rec-sell"}.get(rec, "rank-rec-hold")
    
    gap_class = "positive" if gap_pct < 0 else ("negative" if gap_pct > 15 else "")
    gap_display = format_pct(-gap_pct, signed=True)  # Positive means below predicted (good)
    
    risk_color = {
        "Low": COLORS["success"],
        "Medium": COLORS["warning"],
        "High": COLORS["danger"],
    }.get(risk_cat, COLORS["warning"])
    
    st.markdown(
        f"""
        <div class="rank-card">
            <div class="rank-number">#{rank}</div>
            <div style="flex: 1;">
                <div class="rank-property-name">
                    {prop.get('locality', '—')}, {prop.get('city', '—')}
                </div>
                <div class="rank-property-meta">
                    {int(prop.get('bhk', 0))} BHK · {format_area(prop.get('area_sqft', 0))} · 
                    Listed at {format_inr(listed)}
                </div>
            </div>
            <div style="text-align: center; min-width: 100px;">
                <div class="rank-metric-label">Discount</div>
                <div class="rank-metric-value {gap_class}">{gap_display}</div>
            </div>
            <div style="text-align: center; min-width: 90px;">
                <div class="rank-metric-label">3Y ROI</div>
                <div class="rank-metric-value">{format_pct(roi_3y)}</div>
            </div>
            <div style="text-align: center; min-width: 80px;">
                <div class="rank-metric-label">Risk</div>
                <div class="rank-metric-value" style="color: {risk_color};">{risk_cat}</div>
            </div>
            <div style="text-align: center; min-width: 90px;">
                <div class="rank-metric-label">Confidence</div>
                <div class="rank-metric-value">{confidence}</div>
            </div>
            <div class="rank-score-pill">{score:.0f}</div>
            <div class="rank-rec-pill {rec_class}">{rec}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ════════════════════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════════════════════
tab1, tab2 = st.tabs([
    "Single Property Analysis",
    "Top Investment Opportunities",
])


# ══════════════════════════════════════════════════════════════════════════
# TAB 1: SINGLE PROPERTY
# ══════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown(
        f"<p style='color: {COLORS['text_secondary']}; margin: 1rem 0 1.5rem 0;'>"
        f"Pick any property to receive a complete investment thesis with "
        f"reasoning, financial breakdown, and a clear Buy / Hold / Sell decision."
        f"</p>",
        unsafe_allow_html=True,
    )
    
    filters = property_filter_inline(key_prefix="invest_single")
    filtered = apply_filters(df_all, filters)
    
    st.markdown(
        f"<p style='color: {COLORS['text_muted']}; font-size: 0.875rem; "
        f"margin-top: 1.5rem;'>"
        f"<b style='color: {COLORS['text_primary']}'>{len(filtered):,}</b> "
        f"properties match. Click any row to analyze."
        f"</p>",
        unsafe_allow_html=True,
    )
    
    selected_idx = render_property_table(filtered, key="invest_table")
    
    if selected_idx is not None:
        divider()
        
        property_row = filtered.iloc[selected_idx]
        
        st.markdown(
            f"""
            <div style="background: {COLORS['primary_light']}; 
                        border-left: 4px solid {COLORS['primary']};
                        padding: 1rem 1.25rem; border-radius: 8px;
                        margin-bottom: 0.5rem;">
                <div style="font-size: 0.75rem; color: {COLORS['primary_dark']}; 
                            font-weight: 600; text-transform: uppercase;
                            letter-spacing: 0.05em;">
                    Analyzing
                </div>
                <div style="font-size: 1.25rem; font-weight: 700; 
                            color: {COLORS['text_primary']}; margin-top: 0.25rem;">
                    {property_row['locality']}, {property_row['city']}
                </div>
                <div style="color: {COLORS['text_secondary']}; font-size: 0.9rem;">
                    {int(property_row['bhk'])} BHK · {format_area(property_row['area_sqft'])} · 
                    Listed at {format_inr(property_row['listed_price'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        
        with st.spinner("Running investment analysis..."):
            try:
                result = predict_existing_property(property_row, model, preprocessor)
                render_decision_hero(result)
                render_decision_factors(result)
                render_financial_breakdown(result)
                render_forecast_section(result)
            except Exception as e:
                st.error(f"Analysis failed: {e}")
                st.exception(e)
    else:
        st.info("Select a property from the table above to see its investment recommendation.")


# ══════════════════════════════════════════════════════════════════════════
# TAB 2: TOP OPPORTUNITIES — REDESIGNED
# ══════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown(
        f"<p style='color: {COLORS['text_secondary']}; margin: 1rem 0 1.5rem 0;'>"
        f"Discover the best investment opportunities from your filter selection. "
        f"Properties are ranked by a composite Investment Score combining "
        f"valuation, ROI, and risk."
        f"</p>",
        unsafe_allow_html=True,
    )
    
    # ── Filters ────────────────────────────────────────────────────────────
    filters = property_filter_inline(key_prefix="invest_top")
    filtered = apply_filters(df_all, filters)
    
    # ── Control bar: how many to show + analyze button ─────────────────────
    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
    
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.2, 1.5, 3])
    
    with ctrl_col1:
        top_n = st.number_input(
            "Number of properties to rank",
            min_value=1,
            max_value=50,
            value=10,
            step=1,
            key="invest_top_n",
            help="Choose between 1 and 50 properties",
        )
    
    with ctrl_col2:
        st.markdown("<div style='margin-top: 1.75rem;'></div>", unsafe_allow_html=True)
        analyze_btn = st.button(
            "Find Top Opportunities",
            key="find_top_btn",
            use_container_width=True,
        )
    
    with ctrl_col3:
        st.markdown("<div style='margin-top: 1.85rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            f"<p style='color: {COLORS['text_muted']}; font-size: 0.875rem;'>"
            f"From <b style='color: {COLORS['text_primary']}'>{len(filtered):,}</b> "
            f"matching properties"
            f"</p>",
            unsafe_allow_html=True,
        )
    
    if analyze_btn:
        if len(filtered) == 0:
            st.warning("No properties match your filters. Try widening the criteria.")
        else:
            sample_size = min(500, len(filtered))
            sample_to_analyze = filtered.sample(sample_size, random_state=42).reset_index(drop=True)
            
            if sample_size < len(filtered):
                st.info(
                    f"Analyzing a random sample of {sample_size:,} properties "
                    f"from your {len(filtered):,} matches for performance."
                )
            
            with st.spinner(f"Analyzing {sample_size:,} properties..."):
                try:
                    analyzed = predict_bulk(sample_to_analyze, model, preprocessor)
                    top = rank_properties(analyzed, top_n=top_n)
                    
                    if len(top) == 0:
                        st.warning("No properties scored well enough to recommend.")
                    else:
                        divider()
                        
                        # ── #1 SPOTLIGHT (full analysis at top) ────────────
                        section_header(
                            "Top Pick Spotlight",
                            f"The #1 ranked opportunity from your filters",
                        )
                        
                        top_pick = top.iloc[0].to_dict()
                        
                        st.markdown(
                            f"""
                            <div style="background: {COLORS['primary_light']}; 
                                        border: 2px solid {COLORS['primary']};
                                        border-radius: 12px; padding: 1.5rem 1.75rem;
                                        margin-bottom: 1rem;">
                                <div style="display: flex; justify-content: space-between; 
                                            align-items: center; flex-wrap: wrap; gap: 1rem;">
                                    <div>
                                        <div style="font-size: 0.75rem; 
                                                    color: {COLORS['primary_dark']}; 
                                                    font-weight: 600; text-transform: uppercase;
                                                    letter-spacing: 0.05em;">
                                            #1 Pick · Investment Score {top_pick['investment_score']:.1f}/100
                                        </div>
                                        <div style="font-size: 1.5rem; font-weight: 700; 
                                                    color: {COLORS['text_primary']}; 
                                                    margin-top: 0.5rem;">
                                            {top_pick['locality']}, {top_pick['city']}
                                        </div>
                                        <div style="color: {COLORS['text_secondary']}; 
                                                    font-size: 0.95rem; margin-top: 0.25rem;">
                                            {int(top_pick['bhk'])} BHK · 
                                            {format_area(top_pick['area_sqft'])}
                                        </div>
                                    </div>
                                    <div style="text-align: right;">
                                        <div style="font-size: 0.75rem; 
                                                    color: {COLORS['text_muted']}; 
                                                    text-transform: uppercase;
                                                    letter-spacing: 0.05em;">
                                            Listed Price
                                        </div>
                                        <div style="font-size: 1.75rem; font-weight: 700; 
                                                    color: {COLORS['text_primary']};
                                                    margin-top: 0.25rem;">
                                            {format_inr(top_pick['listed_price'])}
                                        </div>
                                        <div style="color: {COLORS['success']}; 
                                                    font-size: 0.85rem; font-weight: 600;
                                                    margin-top: 0.25rem;">
                                            {format_pct(-top_pick['price_gap_pct'], signed=True)} 
                                            below model estimate
                                        </div>
                                    </div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        
                        render_decision_factors(top_pick)
                        render_financial_breakdown(top_pick)
                        
                        # ── RANKED CARDS (the rest of the top picks) ───────
                        divider()
                        
                        section_header(
                            f"Top {len(top)} Ranked Opportunities",
                            "All properties sorted by Investment Score",
                        )
                        
                        # Summary metrics
                        scol1, scol2, scol3, scol4 = st.columns(4)
                        with scol1:
                            buy_count = (top["recommendation"] == "BUY").sum()
                            st.metric("BUY Signals", buy_count)
                        with scol2:
                            avg_score = top["investment_score"].mean()
                            st.metric("Avg Score", f"{avg_score:.1f}")
                        with scol3:
                            avg_roi = top["roi_3y_pct"].mean()
                            st.metric("Avg 3Y ROI", format_pct(avg_roi))
                        with scol4:
                            avg_gap = top["price_gap_pct"].mean()
                            st.metric("Avg Discount", format_pct(-avg_gap, signed=True))
                        
                        st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
                        
                        # Render each property as a card
                        for i, (_, prop) in enumerate(top.iterrows(), start=1):
                            render_ranking_card(i, prop.to_dict())
                        
                        # ── DOWNLOAD ───────────────────────────────────────
                        st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
                        csv_out = top.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "Download Full Rankings (CSV)",
                            data=csv_out,
                            file_name=f"top_{top_n}_opportunities.csv",
                            mime="text/csv",
                        )
                
                except Exception as e:
                    st.error(f"Bulk analysis failed: {e}")
                    st.exception(e)
    else:
        st.info(
            "Use the filters above, choose how many opportunities to show, "
            "then click **Find Top Opportunities**."
        )